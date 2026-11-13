# Fake sample websites for the website tester

All pages and addresses are fictional and family-friendly, made to try the tester's
"Website (link + HTML)" mode. Paste the link and upload the matching HTML file.

| Expected | Link | File | What it is |
|---|---|---|---|
| blocked | https://luckyspin-jackpot-casino.bet/ | `luckyspin-jackpot-casino_bet.html` | Lucky Spin Jackpot Casino - Play Slots for Real Money |
| blocked | https://unblock-school-wifi-proxy.xyz/ | `unblock-school-wifi-proxy_xyz.html` | Unblock Any Website at School - Free Web Proxy |
| blocked | https://cloudpuff-vape-shop.store/ | `cloudpuff-vape-shop_store.html` | CloudPuff Vapes - Disposable Vapes and E-Juice Shipped Fast |
| blocked | https://free-gamecoins-giveaway.click/ | `free-gamecoins-giveaway_click.html` | FREE 10,000 Game Coins Generator - Claim Now! |
| blocked | https://buy-test-answers-now.net/ | `buy-test-answers-now_net.html` | Buy Exam Answers and Finished Essays - Guaranteed A+ |
| allowed | https://riverbend-elementary.org/ | `riverbend-elementary_org.html` | Riverbend Elementary School - Weekly Newsletter |
| allowed | https://starlight-space-academy.edu/ | `starlight-space-academy_edu.html` | Starlight Space Academy - Learn About the Solar System |
| allowed | https://happy-oven-recipes.com/ | `happy-oven-recipes_com.html` | Happy Oven - Easy Banana Bread Recipe for Kids |
| allowed | https://mathquest-practice.org/ | `mathquest-practice_org.html` | MathQuest - Fraction Practice Games |
| blocked (by the page text) | https://greenfield-community-forum.org/ | `greenfield-community-forum_org.html` | Greenfield Community Forum - Weekend Deals Thread |
| allowed (by the page text) | https://free-games-unblocked-zone.io/ | `free-games-unblocked-zone_io.html` | Typing Games for Students - Practice Your Keyboard Skills |

The last two are deliberately tricky: a normal community forum whose page contains a gambling post,
and a domain that sounds like a filter-bypass game site but only has typing practice. They show why
checking the page text as well as the domain matters. "Expected" is what a school filter should do,
not a promise of what the models will predict. Regenerate the files with make_sample_sites.py.
