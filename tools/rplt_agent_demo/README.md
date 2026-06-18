# ED Triage Agent Demo

This folder turns the post-`phase1` Ada–MIMIC pipeline into a mentor-ready web demo.

## What It Reuses

- `phase7/output_tree_llm/chatbot_tree_structure.json`
  for the chatbot questioning policy
- `phase4/output_llm/models.joblib`
  for the frozen ESI prediction model
- `phase9/generate_sbar_summaries.py`
  for the `X_Collected` payload schema used downstream
- `phase8` + `phase9` validation outputs
  as reusable references behind the demo implementation

## Demo Architecture

- `core/engine.py`
  orchestrates intake, tree traversal, model inference, and summary generation
- `core/model_adapter.py`
  wraps the frozen phase4 random forest
- `core/summary_adapter.py`
  renders a local SBAR-style summary from a phase9-shaped payload
- `server.py`
  serves the frontend and a small JSON API using the Python standard library
- `static/`
  contains the mentor-facing webpage

## Run

```bash
cd TriageAIEval/tools/rplt_agent_demo
bash run_demo.sh
```

Then open:

```text
http://127.0.0.1:8765
```

You can change the bind address if you want to expose it through a forwarded port:

```bash
HOST=0.0.0.0 PORT=9000 bash run_demo.sh
```

For phone testing on the same Wi-Fi, keep the default `HOST=0.0.0.0` and open:

```text
http://<your-computer-ip>:8765
```

## Verified DCC Pipeline

The following pipeline was successfully verified for this project on DCC when the
demo was running on compute node `dcc-adrc-ferc-u-q18-5-2` and the jump host was
`dcc-login-04.oit.duke.edu`.

Important note:

- In this environment, the compute node could not SSH back to the login node.
- The working solution was to keep the demo on the compute node, then forward it
  to the local Mac through a jump host, then expose the local forwarded port with
  `cloudflared`.

### Terminal A: DCC compute node

Keep the demo running on the compute node:

```bash
cd TriageAIEval/tools/rplt_agent_demo
HOST=127.0.0.1 PORT=8765 bash run_demo.sh
```

### Terminal B: local Mac

Forward the compute-node service to the local machine through the DCC login node:

```bash
ssh -N -J zq63@dcc-login-04.oit.duke.edu -L 8876:127.0.0.1:8765 zq63@dcc-adrc-ferc-u-q18-5-2
```

Then the demo is reachable locally at:

```text
http://127.0.0.1:8876
```

Why `8876`?

- Local port `8765` was already occupied on the Mac during testing.
- If your local `8765` is free, you can use `-L 8765:127.0.0.1:8765` instead.

### Terminal C: local Mac

Expose the locally forwarded port as a public HTTPS link:

```bash
cloudflared tunnel --url http://127.0.0.1:8876
```

Cloudflare then returns a public link like:

```text
https://<random-name>.trycloudflare.com
```

That public URL can be opened by:

- your phone
- your advisor
- any device not on the same Wi-Fi or local network

### Operational reminder

The public demo stays alive only while all three of these remain running:

- the compute-node demo process
- the local SSH forwarding command
- the local `cloudflared` process

## Optional LLM Summary

The demo supports three summary modes through `ED_TRIAGE_SUMMARY_MODE`:

- `template`
  always use the local offline summary renderer
- `llm`
  require an LLM summary call
- `auto`
  use LLM if the OpenAI/Azure env vars are present, otherwise fall back to the local renderer

You can keep secrets in a local file:

```bash
cp .env.example .env.local
```

Then fill in:

```bash
ED_TRIAGE_SUMMARY_MODE=llm
OPENAI_CHAT_ENDPOINT=...
OPENAI_API_KEY=...
OPEN_CHAT_MODEL=...
```

`run_demo.sh` automatically sources `.env.local` if it exists.

## Design Notes

- The question policy, ESI model, suggestion mapper, and summary renderer are intentionally separated.
- The current summary module is local and template-based so the demo works offline.
- If you later want to switch to a better decision tree or a new LLM summary module, the adapter layer is where that change should happen.
