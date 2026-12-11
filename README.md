## where-to-web
# Where? · trip planner in the browser 

Tell when you're free, where you start and what you like; it finds real options (flights, trains, roads, weather, places) and shows them on a map. Everything runs in the visitor's browser, so there is no additional server.

- a fine-tuned **Qwen3.5-0.8B** (WebLLM + WebGPU) decides which tool to call with which arguments, or asks;
- the travel code in **Python runs in the browser** (Pyodide, `py.zip`): it calls the public data services
  directly, applies the rules (date words → dates, argument repairs, guards, fact check) and writes the answers
  from templates, so times, prices and links always come from the data;
- the map is MapLibre with OpenFreeMap tiles.

Needs Chrome or Edge on a computer (WebGPU). The first visit downloads ≈ 440 MB (model + Python), then it is
cached by the browser.

## Files

| | |
|---|---|
| `index.html`, `style.css`, `app.js` | the page, the model and the agent loop |
| `config.js` | **the one setting:** your Hugging Face username (where the weights are) |
| `py.zip` | the travel code for the browser (built by `scripts/build_py.py`) |
| `py/` | the same code, unpacked (readable; `py/httpx.py` and `py/kamapi.py` are browser-specific) |
| `data/chat_template.jinja` | the model's chat template, exactly as in training |
| `scripts/build_py.py` | rebuilds `py/` and `py.zip` from the MCP project (`MCP_traveling_composition`) |
| `scripts/node_test.mjs` | tests the browser Python under Node with Pyodide |

The weights are **not** in this repository (GitHub refuses files over 100 MB); they go to Hugging Face (https://huggingface.co/alenkaz/qwen3.5-0.8b-travel-v2-q4f16_1-MLC). 



