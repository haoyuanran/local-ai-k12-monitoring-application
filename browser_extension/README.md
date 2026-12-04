# K-12 Filter: Brave extension (research prototype)

This extension sends each page you open in Brave to the K-12 filter server and covers the page if the server blocks
it. The server runs on this PC (`http://127.0.0.1:8765`, the default) or on the school's own network; it never
needs the internet, and the extension talks to nothing else.

## 1. Start the server

Double-click **`K-12 Filter Server.exe`** in `E:\MA research`, or run `python filter_server.py`. Keep the window open
while you browse; closing it stops the filter. It is ready when it prints `ready on ...`, and it prints one line for
each page it decides on.

Useful options (`python filter_server.py --help` lists them all):

| Option | What it does |
|---|---|
| `--host 0.0.0.0 --client-key KEY` | Serve the whole school network; every device must send KEY |
| `--admin-key KEY` | Key for the IT admin console `/admin` (default: a new random key, printed at start) |
| `--counselor-key KEY` | Key for the counselor console `/counselor` (default: a new random key, printed at start) |
| `--reports` | Store danger reports (off by default); `--report-days 7` deletes them after 7 days |
| `--reviewer google/gemma-4-E2B-it` | A small local LLM reviews the pieces the text model flags (about 2.7 GB of GPU memory). Off by default: in testing it removed some wrong blocks but missed more blocked text (see `evaluation/LOG.md`, section 7) |
| `--cert FILE --keyfile FILE` | HTTPS with a certificate from the school's own certificate authority |
| `--text-model`, `--domain-model`, `--group`, `--run`, `--port` | Pick saved models, runs and the port |

The default models are DeBERTa-v3 (base) for both the domain and the page text.

## 2. Load the extension in Brave (once)

1. Open `brave://extensions`.
2. Turn on **Developer mode** (top right).
3. Click **Load unpacked** and select this folder (`E:\MA research\browser_extension`).
4. Pin the extension using the puzzle icon in the toolbar, so its badge stays visible.

After you edit any extension file, click the reload arrow on the extension's card in `brave://extensions`.
For a school server, open the control panel and set **Server address** (for example `http://192.168.1.20:8765`) and
the **Device key**.

## 3. What happens to a page

1. **The school's lists** (`policy/`, changed on the admin dashboard): a blocklisted site is blocked at once; an
   allowlisted site skips the domain check. A preloaded list of educational, school-tool and crisis-help sites
   ships in `policy/allowlist_preloaded.txt`. Page text on preloaded sites is still checked and can block the page.
   Sites the staff allowed themselves (their allowlist, which includes approved unblock requests) are not blocked
   for their text; their text is still checked for danger alerts.
2. **The domain.** Look-alikes of well-known sites (`g00gle.com`, `paypal-login.com`) are blocked (`lookalike.py`).
   Otherwise the domain model judges it. A subdomain of a well-known allowed site is judged by its main domain
   (`classroom.google.com` as `google.com`), because the model learned that subdomains look blocked; hosting
   platforms (`name.blogspot.com`, `name.github.io`) are still judged by their full address
   (`trusted_main_domains.txt`, `make_trusted_domains.py`).
3. **The page text**, in pieces of about 1,000 characters. Spelling tricks are undone first (`normalize.py`:
   `g4mbl1ng`, `s.e.x`, `mOcKiNg CaSe`). If the server runs with a reviewer, the LLM decides the flagged pieces.
4. **Danger reports** (only with `--reports`): if blocked text suggests someone may be in danger (self-harm,
   threats, drugs or weapons, sexual content involving minors), the server asks the extension for the page's HTML
   and stores it for the school's staff. A device can only send a report for a page the server asked about.
5. **Text that appears later** (a new email or chat message minutes after the page loaded; on by default): the
   extension keeps watching the page while it is open and sends only the lines that are new, at most every 10
   seconds, once there are at least 20 new characters (so a ticking clock is not sent). Text inside editors is left
   to the next point, so a page is never covered while the student is typing.
6. **Text the student types** (off by default; "Check what the student types" in the control panel): text boxes,
   text areas and editors such as an email draft are checked after a 3-second pause in typing or when the box loses
   focus, for danger reports only. It never covers the page. Passwords and other kinds of fields are never read.
   This goes further than checking what students read, so it is the school's decision.
7. **The server's cache** remembers answers for 10 minutes by address, title and a fingerprint of the text, so new
   text on the same address is always checked.

Test page for 5-7: `sample_sites/late-text-test.html` (instructions in the file).

## 4. Use it

- **The on/off switch** is at the top of the popup and the control panel, or press **Alt+Shift+F** (testing only;
  a student build would take its settings from managed browser policy).
- **The badge** shows `OK`, `BLK` (blocked), `...` (checking), `?` (server not reachable), `skip` (allowed on this
  device) or `OFF`.
- **A blocked page** is covered by a notice with the reasons and the highest-scoring pieces of text, and the buttons
  **Go back**, **Request unblock** (the student writes why; the request goes to the admin dashboard),
  **Show page anyway (testing)** and **Allow on this device (testing)**.
- **The popup** shows the server, the current page's result and the basic settings.
- **The control panel** (popup → **Control panel**) has the server address and device key, the models (switched on
  the server without a restart), the LLM review range, what gets checked, and the device-only allow list.
- **Two staff consoles ("LocalGuard")**, each with its own key. The IT admin console (`http://SERVER:8765/admin`)
  shows server status, unblock requests, the allow and block lists and device set-up, and only the number of
  alerts. The counselor console (`http://SERVER:8765/counselor`) shows the alerts: the flagged text and all words on
  the page the server judged, a screenshot of the visible tab (pixelated for child-safety alerts), the saved page,
  the last pages in that tab, status (needs review, seen, verified concern, false alarm) and print / PDF.

## Brave notes

- Brave Shields stays on and doesn't interfere. The extension talks to the server from its background worker, not
  from the page.
- To use the extension in private windows, open its **Details** in `brave://extensions` and turn on **Allow in Private**.
- Brave's own pages (`brave://...`), the Chrome Web Store and PDF viewers can't be checked.

## Limitations (worth mentioning in the thesis)

- **Bypassable as a prototype.** A student could remove the extension, use another browser or switch it off. A
  school would force-install it and lock its settings with device management (see `docs/threat_model.md`).
- **Fails open.** If the server is not reachable, pages are shown.
- **What gets checked.** Visible page text, text that appears later (with "Check text that appears later"; with it
  off, only up to two re-checks in the first 30 seconds) and, if the school turns it on, typed text. Images,
  videos, embedded frames (some webmail shows emails in frames) and canvas text aren't checked. The page is visible briefly while it is checked.
- **Model limits.** English training data; long pages are cut to the first 50 pieces.
- **Off campus.** Devices taken home can't reach a server on the school network; see the paper for the options.
- **Privacy.** Page text goes only to the school's server, which keeps a 10-minute in-memory cache and no browsing
  log on disk. Danger reports are off by default and deleted after `--report-days`.
