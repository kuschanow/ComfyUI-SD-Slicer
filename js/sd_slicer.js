// SD-Slicer — per-block merge UI, shared by all merge nodes.
//
// Each merge node grows a dynamic list of input ports and shows a per-block
// weight grid following  W_out = k * Σ w_i * source_i. The node kind only
// differs by input prefix and socket type:
//     SDSlicerLayerMerge -> model_ (MODEL)
//     SDSlicerVAEMerge   -> vae_   (VAE)
//     SDSlicerAnyMerge   -> src_   (*)
//
// Responsibilities:
//   1. Dynamic ports: keep exactly one empty trailing input, min two.
//   2. Weight editor: one weight column per connected source plus a k column.
// The block list is fetched after one workflow run (nodes cache it and expose
// it over a shared HTTP endpoint). All values live in the hidden "config"
// STRING widget (JSON) — the single source of truth read by Python.
//
// Config schema:
//   { "default": { "weights": { "<suffix>": number }, "k": number },
//     "blocks":  { "<block_id>": { "weights": { "<suffix>": number }, "k": number } } }

import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

// nodeName -> { prefix, type }
const NODE_CONFIGS = {
    SDSlicerLayerMerge: { prefix: "model_", type: "MODEL" },
    SDSlicerVAEMerge: { prefix: "vae_", type: "VAE" },
    SDSlicerAnyMerge: { prefix: "src_", type: "*" },
};

// Standard merge formulas. `minN` = minimum connected sources it makes sense for.
// Empty formula = built-in weighted sum (works for any N). Variables are positional:
// a,b,c… = inputs, w1,w2,w3… = per-block weights, k = multiplier.
const PRESETS = [
    { label: "Weighted sum (default)", minN: 1, formula: "" },
    { label: "Interpolate — lerp(a, b, s2)", minN: 2, formula: "lerp(a, b, s2)" },
    { label: "Weighted subtraction — a − s2·b", minN: 2, formula: "a - s2*b" },
    { label: "Add difference — a + s2·(b − c)", minN: 3, formula: "a + s2*(b - c)" },
    { label: "Triple weighted — k·(s1·a + s2·b + s3·c)", minN: 3, formula: "k*(s1*a + s2*b + s3*c)" },
];
const FORMULA_HELP =
    "vars: a,b,c… = inputs · s1,s2… = weights (sN fields) · k · n | funcs: lerp, clamp, abs, min, max, sign, sqrt";

// ---------------------------------------------------------------------------
// Config helpers
// ---------------------------------------------------------------------------
function readConfig(widget) {
    try {
        const c = JSON.parse(widget.value || "{}");
        return c && typeof c === "object" ? c : {};
    } catch (e) {
        return {};
    }
}

function writeConfig(widget, cfg) {
    widget.value = JSON.stringify(cfg);
}

function ensureShape(cfg, baseSuffix) {
    if (!cfg.default || typeof cfg.default !== "object") cfg.default = {};
    if (!cfg.default.weights) cfg.default.weights = { [baseSuffix]: 1.0 };
    if (cfg.default.k == null) cfg.default.k = 1.0;
    if (!cfg.blocks || typeof cfg.blocks !== "object") cfg.blocks = {};
    return cfg;
}

// ---------------------------------------------------------------------------
// Dynamic ports (parametrized by prefix/type)
// ---------------------------------------------------------------------------
function inputRe(prefix) {
    return new RegExp("^" + prefix.replace(/[.*+?^${}()|[\]\\]/g, "\\$&") + "(\\d+)$");
}

function inputIndices(node, re) {
    const out = [];
    for (let i = 0; i < node.inputs.length; i++) {
        if (re.test(node.inputs[i].name)) out.push(i);
    }
    return out;
}

function suffixOf(node, i, re) {
    return parseInt(re.exec(node.inputs[i].name)[1], 10);
}

function connectedSuffixes(node, re) {
    const out = [];
    for (let i = 0; i < node.inputs.length; i++) {
        const m = re.exec(node.inputs[i].name);
        if (m && node.inputs[i].link != null) out.push(parseInt(m[1], 10));
    }
    return out.sort((a, b) => a - b);
}

// Columns to render: connected sources, or the first two ports while empty.
function editorSuffixes(node, re) {
    let s = connectedSuffixes(node, re);
    if (s.length === 0) {
        s = inputIndices(node, re).slice(0, 2).map((i) => suffixOf(node, i, re));
    }
    return s;
}

// Keep exactly one empty trailing input; grow on demand, min two ports.
function syncInputs(node, cfg) {
    const re = inputRe(cfg.prefix);
    let changed = true;
    while (changed) {
        changed = false;
        const idxs = inputIndices(node, re);
        if (idxs.length > 2) {
            const last = idxs[idxs.length - 1];
            const prev = idxs[idxs.length - 2];
            if (node.inputs[last].link == null && node.inputs[prev].link == null) {
                node.removeInput(last);
                changed = true;
            }
        }
    }
    const idxs = inputIndices(node, re);
    if (idxs.every((i) => node.inputs[i].link != null)) {
        const maxSuffix = Math.max(...idxs.map((i) => suffixOf(node, i, re)));
        node.addInput(`${cfg.prefix}${maxSuffix + 1}`, cfg.type);
    }
}

// ---------------------------------------------------------------------------
// DOM helpers
// ---------------------------------------------------------------------------
function numberInput(value, onChange, width) {
    const el = document.createElement("input");
    el.type = "number";
    el.step = "0.05";
    el.value = String(value);
    el.style.width = width;
    el.style.boxSizing = "border-box";
    el.addEventListener("change", () => {
        const v = parseFloat(el.value);
        onChange(Number.isFinite(v) ? v : 0);
    });
    return el;
}

function label(text, title, flex) {
    const s = document.createElement("span");
    s.textContent = text;
    if (title) s.title = title;
    if (flex) s.style.flex = flex;
    return s;
}

// ---------------------------------------------------------------------------
// Extension
// ---------------------------------------------------------------------------
app.registerExtension({
    name: "sd_slicer.merge",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        const cfgDef = NODE_CONFIGS[nodeData.name];
        if (!cfgDef) return;

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;
            const node = this;

            const cfgWidget = node.widgets?.find((w) => w.name === "config");
            if (!cfgWidget) return r;

            cfgWidget.hidden = true;
            cfgWidget.computeSize = () => [0, -4];

            const container = document.createElement("div");
            Object.assign(container.style, {
                display: "flex", flexDirection: "column", gap: "6px", padding: "6px",
                fontSize: "11px", fontFamily: "monospace", boxSizing: "border-box",
                // Fill the height the canvas gives the widget; clip overflow so the UI never
                // spills outside the node frame when the node is shrunk (the list scrolls).
                width: "100%", height: "100%", minHeight: "0", overflow: "hidden",
            });

            const btn = document.createElement("button");
            btn.textContent = "🔄 Refresh block list";
            btn.style.cursor = "pointer";

            const hint = document.createElement("div");
            hint.textContent = "Run the workflow once, then refresh.";
            hint.style.opacity = "0.7";

            // --- Formula section --------------------------------------------
            const presetSel = document.createElement("select");
            presetSel.style.width = "100%";
            presetSel.style.boxSizing = "border-box";

            const formulaInput = document.createElement("input");
            formulaInput.type = "text";
            formulaInput.placeholder = "custom formula, e.g.  a + s2*(b - c)   (empty = weighted sum)";
            formulaInput.style.width = "100%";
            formulaInput.style.boxSizing = "border-box";

            const formulaHelp = label(FORMULA_HELP, "", null);
            formulaHelp.style.opacity = "0.6";
            formulaHelp.style.fontSize = "10px";

            const defRow = document.createElement("div");
            Object.assign(defRow.style, { display: "flex", gap: "4px", alignItems: "center" });

            const filter = document.createElement("input");
            filter.type = "text";
            filter.placeholder = "filter blocks…";
            filter.style.width = "100%";
            filter.style.boxSizing = "border-box";

            const list = document.createElement("div");
            Object.assign(list.style, {
                // Fill the remaining widget height and scroll past it, so the list grows and
                // shrinks with the node instead of stopping at a fixed cap.
                display: "flex", flexDirection: "column", gap: "3px",
                flex: "1 1 auto", minHeight: "0",
                overflowY: "auto", border: "1px solid rgba(255,255,255,0.15)",
                borderRadius: "4px", padding: "4px",
            });

            container.append(btn, hint, presetSel, formulaInput, formulaHelp, defRow, filter, list);

            node.addDOMWidget("sdslicer_ui", "ui", container, { serialize: false });

            // Enforce a minimum node height so the UI can't be crushed. This only clamps to a
            // constant floor (never derives height from content or node.size), so it can't
            // create the resize feedback loop that node-linked sizing would.
            const MIN_NODE_H = 340;
            const _prevResize = node.onResize;
            node.onResize = function (size) {
                const r = _prevResize ? _prevResize.apply(this, arguments) : undefined;
                const s = size || node.size;
                if (s && s[1] < MIN_NODE_H) s[1] = MIN_NODE_H;
                return r;
            };
            if (node.size && node.size[1] < MIN_NODE_H) node.size[1] = MIN_NODE_H;

            const W = "48px";
            const re = inputRe(cfgDef.prefix);

            // Rebuild the preset dropdown for the current source count, and sync the
            // selection with the formula text (matching preset, or "custom").
            function rebuildPresets(nSources) {
                const cur = (readConfig(cfgWidget).formula || "").trim();
                presetSel.innerHTML = "";
                const usable = PRESETS.filter((p) => nSources >= p.minN);
                let matched = false;
                for (const p of usable) {
                    const opt = document.createElement("option");
                    opt.value = p.formula;
                    opt.textContent = p.label;
                    if (p.formula.trim() === cur) {
                        opt.selected = true;
                        matched = true;
                    }
                    presetSel.append(opt);
                }
                if (!matched) {
                    const opt = document.createElement("option");
                    opt.value = " custom";
                    opt.textContent = "— custom —";
                    opt.selected = true;
                    presetSel.append(opt);
                }
                formulaInput.value = cur;
            }

            presetSel.addEventListener("change", () => {
                if (presetSel.value === " custom") return;
                const c = readConfig(cfgWidget);
                c.formula = presetSel.value;
                writeConfig(cfgWidget, c);
                formulaInput.value = presetSel.value;
            });

            formulaInput.addEventListener("change", () => {
                const c = readConfig(cfgWidget);
                c.formula = formulaInput.value.trim();
                writeConfig(cfgWidget, c);
                rebuildPresets(editorSuffixes(node, re).length);
            });

            function renderDefaultRow(suffixes) {
                defRow.innerHTML = "";
                const cfg = ensureShape(readConfig(cfgWidget), suffixes[0] ?? 1);
                defRow.append(label("default", "Applied to blocks without an explicit override", "1"));
                for (const sfx of suffixes) {
                    defRow.append(label(`s${sfx}`, `weight of ${cfgDef.prefix}${sfx}`));
                    const val = cfg.default.weights[sfx] != null ? cfg.default.weights[sfx] : 0;
                    defRow.append(numberInput(val, (v) => {
                        const c = ensureShape(readConfig(cfgWidget), suffixes[0] ?? 1);
                        c.default.weights[sfx] = v;
                        writeConfig(cfgWidget, c);
                    }, W));
                }
                defRow.append(label("k", "multiplier applied to the whole block"));
                defRow.append(numberInput(cfg.default.k, (v) => {
                    const c = ensureShape(readConfig(cfgWidget), suffixes[0] ?? 1);
                    c.default.k = v;
                    writeConfig(cfgWidget, c);
                }, W));
            }

            function renderRows(blocks, suffixes) {
                list.innerHTML = "";
                const cfg = ensureShape(readConfig(cfgWidget), suffixes[0] ?? 1);
                const term = filter.value.trim().toLowerCase();

                for (const b of blocks) {
                    if (term && !b.id.toLowerCase().includes(term)) continue;

                    const row = document.createElement("div");
                    Object.assign(row.style, { display: "flex", gap: "4px", alignItems: "center" });

                    const lbl = label(b.id, `${b.id} — ${b.n} tensor(s)`, "1");
                    lbl.style.overflow = "hidden";
                    lbl.style.textOverflow = "ellipsis";
                    lbl.style.whiteSpace = "nowrap";
                    row.append(lbl);

                    const entry = cfg.blocks[b.id] || {};
                    const entryW = entry.weights || {};
                    const getW = (sfx) => {
                        if (entryW[sfx] != null) return entryW[sfx];
                        if (cfg.default.weights[sfx] != null) return cfg.default.weights[sfx];
                        return 0;
                    };
                    const kVal = entry.k != null ? entry.k : cfg.default.k;
                    const ensureEntry = (c) => {
                        if (!c.blocks[b.id]) c.blocks[b.id] = { weights: {}, k: kVal };
                        if (!c.blocks[b.id].weights) c.blocks[b.id].weights = {};
                        // Write the full weight map (every connected source) so an override is
                        // never partial. A partial map would drop unmentioned sources to 0 in
                        // the engine even though the UI shows their default value.
                        for (const s of suffixes) {
                            if (c.blocks[b.id].weights[s] == null) c.blocks[b.id].weights[s] = getW(s);
                        }
                        return c.blocks[b.id];
                    };

                    for (const sfx of suffixes) {
                        row.append(numberInput(getW(sfx), (v) => {
                            const c = ensureShape(readConfig(cfgWidget), suffixes[0] ?? 1);
                            ensureEntry(c).weights[sfx] = v;
                            writeConfig(cfgWidget, c);
                        }, W));
                    }
                    row.append(numberInput(kVal, (v) => {
                        const c = ensureShape(readConfig(cfgWidget), suffixes[0] ?? 1);
                        ensureEntry(c).k = v;
                        writeConfig(cfgWidget, c);
                    }, W));
                    list.append(row);
                }
            }

            node._sdslicerBlocks = [];
            node._sdslicerRender = function () {
                const suffixes = editorSuffixes(node, re);
                rebuildPresets(suffixes.length);
                renderDefaultRow(suffixes);
                renderRows(node._sdslicerBlocks, suffixes);
            };

            const cfg0 = ensureShape(readConfig(cfgWidget), 1);
            const saved = Object.keys(cfg0.blocks).map((id) => ({ id, n: 0 }));
            if (saved.length) node._sdslicerBlocks = saved;
            node._sdslicerRender();

            filter.addEventListener("input", () => node._sdslicerRender());

            btn.addEventListener("click", async () => {
                try {
                    const res = await api.fetchApi(`/sd_slicer/blocks/${node.id}`);
                    const data = await res.json();
                    if (!Array.isArray(data) || data.length === 0) {
                        hint.textContent = "No blocks cached yet — run the workflow once, then refresh.";
                        return;
                    }
                    node._sdslicerBlocks = data;
                    hint.textContent = `${data.length} block(s). sN = weight of ${cfgDef.prefix}N, k = multiplier.`;
                    node._sdslicerRender();
                } catch (e) {
                    hint.textContent = "Failed to fetch block list: " + e;
                }
            });

            syncInputs(node, cfgDef);
            return r;
        };

        const onConnectionsChange = nodeType.prototype.onConnectionsChange;
        nodeType.prototype.onConnectionsChange = function (type, index, connected, link_info, ioSlot) {
            const r = onConnectionsChange ? onConnectionsChange.apply(this, arguments) : undefined;
            if (type === LiteGraph.INPUT) {
                syncInputs(this, cfgDef);
                this._sdslicerRender?.();
                this.setDirtyCanvas?.(true, true);
            }
            return r;
        };
    },
});
