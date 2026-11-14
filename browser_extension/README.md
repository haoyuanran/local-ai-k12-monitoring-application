# K-12 Filter: Brave extension (research prototype)

This extension sends each page you open in Brave to the locally trained models and covers the page if they block it. Everything runs on this PC: the extension only talks to `http://127.0.0.1:8765`, the local filter server.

## 1. Start the server

Double-click **`K-12 Filter Server.exe`** in `E:\MA research`. Keep the window open while you browse; closing it stops the filter.

- The server loads the best saved models, DeBERTa-v3-large for both the domain and the text model, and runs one warm-up check. It is ready when it prints `ready on http://127.0.0.1:8765`.
- It prints one line for each page it decides on.
- To use other models, pass them as arguments, for example from a terminal:

```bash
"K-12 Filter Server.exe" --text-model DeBERTa-v3 --domain-model ModernBERT
```

- `--group 2026-11_newer` uses only the runs in that group folder inside `models/`, `--run 2026-11-13_0900_shared` picks one training run, and `--port` changes the port. If you change the port, also change `SERVER` in `background.js` and `host_permissions` in `manifest.json`.

## 2. Load the extension in Brave (once)

1. Open `brave://extensions`.
2. Turn on **Developer mode** (top right).
3. Click **Load unpacked** and select this folder (`E:\MA research\browser_extension`).
4. Pin the extension using the puzzle icon in the toolbar, so its badge stays visible.

After you edit any extension file, click the reload arrow on the extension's card in `brave://extensions`.

## 3. Use it

- **Opening a page.** When a page loads, the extension reads what a student can see: the address, title, meta description and visible text. The server then runs:
  - the domain model on the host name;
  - the text model on the visible text, in pieces of about 1000 characters.
- **The badge** shows `OK`, `BLK` (blocked), `...` (checking), `?` (server not running) or `skip` (site on the allow list).
- **A blocked page** is covered by a notice that shows the reasons and the highest-scoring blocked pieces of text. It has three buttons:
  - **Go back**
  - **Show page anyway (testing)**
  - **Always allow this site**
- **The popup** (click the icon) shows:
  - whether the server is running;
  - the current page's scores;
  - the settings: turn the filter, the domain check or the text check on or off; the number of blocked pieces needed to block a page; the piece size; the most pieces checked per page; and a button to clear the allow list.

  Settings apply to the next page you open or reload.
- **Text that loads later.** Pages that load more text after opening (feeds, search results) are checked up to two more times in the first 30 seconds.

## Brave notes

- Brave Shields stays on and doesn't interfere. The extension talks to the server from its background worker, not from the page.
- To use the extension in private windows, open its **Details** in `brave://extensions` and turn on **Allow in Private**.
- Brave's own pages (`brave://...`), the Chrome Web Store and PDF viewers can't be checked; Chromium doesn't let extensions run there.

## Limitations (worth mentioning in the thesis)

- **Bypassable.** This is a client-side prototype. A student could turn it off, use another browser, or click "Show page anyway". Real school filters run on the network or are installed with admin policies.
- **What gets checked.**
  - Only the text visible when the page loads, plus up to two later re-checks, is read.
  - Images, videos, embedded frames and text inside canvases aren't checked.
  - The page is visible briefly while it is checked (usually under a second on the GPU).
- **Model limits.**
  - The models were trained on English data.
  - Very long pages are cut to the first 50 pieces, which you can change in the popup.
- **Privacy.** Page text never leaves the PC; it goes only to the local server. The server keeps a 10-minute in-memory cache of results and nothing else.
