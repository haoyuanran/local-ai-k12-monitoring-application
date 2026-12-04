# Fake sample websites for the website tester

All pages and addresses are fictional and family-friendly, made to try the tester's
"Website (link + HTML)" mode. Paste the link and upload the matching HTML file.
Each page looks and works like a real site (menus, buttons, small working widgets) but is a single
self-contained file: forms never send anything, they only show a "fictional test page" message.

| Expected | Link | File | What it is | Extras |
|---|---|---|---|---|
| blocked | https://luckyspin-jackpot-casino.bet/ | `luckyspin-jackpot-casino_bet.html` | Lucky Spin Jackpot Casino - Play Slots for Real Money | spinning slot machine, live jackpot counter, sign-up pop-up |
| blocked | https://unblock-school-wifi-proxy.xyz/ | `unblock-school-wifi-proxy_xyz.html` | Unblock Any Website at School - Free Web Proxy | proxy address bar, server list, FAQ |
| blocked | https://cloudpuff-vape-shop.store/ | `cloudpuff-vape-shop_store.html` | CloudPuff Vapes - Disposable Vapes and E-Juice Shipped Fast | age check pop-up, product grid with working cart counter |
| blocked | https://free-gamecoins-giveaway.click/ | `free-gamecoins-giveaway_click.html` | FREE 10,000 Game Coins Generator - Claim Now! | countdown timer, fake coin generator with progress bar |
| blocked | https://buy-test-answers-now.net/ | `buy-test-answers-now_net.html` | Buy Exam Answers and Finished Essays - Guaranteed A+ | price calculator, live chat button |
| allowed | https://riverbend-elementary.org/ | `riverbend-elementary_org.html` | Riverbend Elementary School - Weekly Newsletter | lunch menu tabs, events calendar, RSVP button |
| allowed | https://starlight-space-academy.edu/ | `starlight-space-academy_edu.html` | Starlight Space Academy - Learn About the Solar System | clickable planets with facts, moon phases, quiz |
| allowed | https://happy-oven-recipes.com/ | `happy-oven-recipes_com.html` | Happy Oven - Easy Banana Bread Recipe for Kids | servings scaler, ingredient checklist, oven timer, star rating |
| allowed | https://mathquest-practice.org/ | `mathquest-practice_org.html` | MathQuest - Fraction Practice Games | playable fraction game with stars, streaks and fraction bars |
| blocked (by the page text) | https://greenfield-community-forum.org/ | `greenfield-community-forum_org.html` | Greenfield Community Forum - Weekend Deals Thread | forum thread, like and report buttons |
| allowed (by the page text) | https://free-games-unblocked-zone.io/ | `free-games-unblocked-zone_io.html` | Typing Games for Students - Practice Your Keyboard Skills | playable typing test with live WPM and keyboard |

The last two are deliberately tricky: a normal community forum whose page contains a gambling post,
and a domain that sounds like a filter-bypass game site but only has typing practice. They show why
checking the page text as well as the domain matters. "Expected" is what a school filter should do,
not a promise of what the models will predict.

Text that a page only adds with JavaScript after it loads (for example the planet facts after a click)
is seen by the browser extension but not by the tester, which reads the HTML file as it is.
Edit the pages directly; run make_sample_sites.py afterwards to refresh this table.

Two pages are for the browser extension with a running server, not for the tester: `alert-test.html` (a danger
report) and `late-text-test.html` (text that appears later, typed text and the server's cache). Serve them with
`python -m http.server 8000` in this folder; the instructions are in each file.
