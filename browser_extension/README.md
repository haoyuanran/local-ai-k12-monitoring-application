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
  - the domain model on the address. The domain model wrongly blocks most subdomains of big sites, because in its training data almost all subdomains were blocked. So a subdomain of a well-known allowed site is judged by that site's main domain: `classroom.google.com` is judged as `google.com`. "Well-known" means the main domain is allowed, in the Tranco top 100,000, and not a hosting platform (a main domain with 20 or more blocked subdomains, such as `blogspot.*`, `tumblr.com` or `github.io`); the list is `trusted_main_domains.txt`, built by `make_trusted_domains.py`. Everything else is judged by its full address. To judge the full address instead, change **Which part of the address the domain model judges** in the control panel;
  - the text model on the visible text, in pieces of about 1000 characters.
- **The on/off switch** is at the top of the popup and the control panel, or press **Alt+Shift+F**. It applies at once to every open tab: off removes any block notice and shows `OFF` on the badge; on checks the open pages again. To change the shortcut, open `brave://extensions/shortcuts`.
- **The badge** shows `OK`, `BLK` (blocked), `...` (checking), `?` (server not running), `skip` (site on the allow list) or `OFF` (filter switched off).
- **A blocked page** is covered by a notice that shows the reasons and the highest-scoring blocked pieces of text. It has three buttons:
  - **Go back**
  - **Show page anyway (testing)**
  - **Always allow this site**
- **The popup** (click the icon) shows:
  - whether the server is running;
  - the on/off switch;
  - the current page's scores;
  - the settings: turn the domain check or the text check on or off; the number of blocked pieces needed to block a page; the piece size; the most pieces checked per page; and a button to clear the allow list.

  Settings apply to the next page you open or reload.
- **The control panel** (the popup's **Control panel** button, or right-click the icon → **Options**) opens in a tab:
  - **Models:** pick the domain and page text models from any saved run (filter by group folder, e.g. `2026-11_newer`) and click **Load these models**. The server switches without a restart; pages aren't checked while it loads. **Best models** picks DeBERTa-v3-large again. The server window prints `switched models ...`.
  - **Second opinion from Qwen:** when the main model's P(blocked) for a piece (or the domain) is inside a range you set, Qwen 2.5 7B decides instead. Set the lower and upper bounds with the number boxes or the two sliders (default 0.20–0.80); the range doesn't have to be centred. Presets: narrow 0.40–0.60, wide 0.20–0.80, everything allowed (0.00–0.50, double-checks what the main model lets through), everything blocked (0.50–1.00), and everything (0–1). It can be turned on for page text and for the domain separately (off by default; Qwen got only 59% of domains right). The block notice and popup show `0.412 -> Qwen 0.873` for pieces Qwen decided.
  - **Settings** and the **allow list** (remove sites one by one).
  - GPU memory: Qwen (about 5.5 GB) plus DeBERTa-v3-large nearly fill 8 GB. If they don't fit, Windows moves part of them into normal RAM and checks get slower.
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
