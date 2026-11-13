#!/usr/bin/env python3
"""
Generated ("synthetic") domains and texts for the K-12 filter datasets.

Everything in this file was written by Claude (Anthropic) for this project.
The entries are NOT real websites or real messages: they are assembled from
hand-written templates and word lists, and every row built from them is
marked `generated = 1` and `source = 'claude_generated'` in
domainsWithClaude.db / textsWithClaude.db.

Purpose: the real data has almost no examples of some K-12 block categories
(gambling, exam cheating, school-filter circumvention, scams aimed at
students, vape sales to minors). Each blocked category here comes with an
"allowed" category on the same topic (probability lessons, tutoring, the
school network policy, real account notices, health class), so a model has
to learn the difference in meaning, and "is generated" is not itself a clue.

Not generated on purpose: sexual content, hate speech, violence, self-harm.
The real datasets cover those, and writing more of it is not needed.

Usage (normally called from build_balanced_dbs.py):
  from synthetic_data import generate_domains, generate_texts
  generate_domains(n_per_class=50_000, seed=42)   -> list of (domain, category)
  generate_texts(n_per_class=10_000, seed=42)     -> list of (text, category)
"""

import random
import re

# --------------------------------------------------------------------------- #
# Categories: name -> (action, policy group). Blocked and allowed are paired.
# --------------------------------------------------------------------------- #
DOMAIN_CATEGORIES = {
    "claude_gambling_site":   ("block", "mature"),
    "claude_cheating_site":   ("block", "academic_integrity"),
    "claude_proxy_site":      ("block", "circumvention"),
    "claude_scam_site":       ("block", "security"),
    "claude_vape_shop":       ("block", "mature"),
    "claude_school_site":     ("allow", "education"),
    "claude_learning_site":   ("allow", "education"),
    "claude_local_business":  ("allow", "general"),
    "claude_community_site":  ("allow", "general"),
    "claude_personal_site":   ("allow", "general"),
}
TEXT_CATEGORIES = {
    "claude_gambling_promo":     ("block", "mature"),
    "claude_cheating_service":   ("block", "academic_integrity"),
    "claude_filter_bypass":      ("block", "circumvention"),
    "claude_scam_message":       ("block", "security"),
    "claude_vape_sales":         ("block", "mature"),
    "claude_probability_sports": ("allow", "education"),   # pairs with gambling
    "claude_study_help":         ("allow", "education"),   # pairs with cheating
    "claude_network_policy":     ("allow", "education"),   # pairs with filter bypass
    "claude_real_notice":        ("allow", "general"),     # pairs with scams
    "claude_health_class":       ("allow", "education"),   # pairs with vape sales
}

# --------------------------------------------------------------------------- #
# Shared word lists
# --------------------------------------------------------------------------- #
TOWNS = """ashford bayview brookside cedarville clearwater crestwood eastfield elmwood fairhaven
glenwood greenville hillcrest hollyridge kingsport lakeside laurelton maplewood meadowbrook
millbrook northgate oakdale pinecrest riverside rockford rosedale sandpoint shelbyville
silverlake springdale stonebridge summitview sunnydale thornhill westbrook willowcreek
woodland yorktown harborview fox-hollow red-oak blue-ridge pine-valley cherry-hill
""".split()
STATES = "al ak az ar ca co ct de fl ga id il in ia ks ky la me md ma mi mn ms mo mt ne nv nh nj nm ny nc nd oh ok or pa ri sc sd tn tx ut vt va wa wv wi wy".split()
MASCOTS = "eagles tigers panthers wildcats falcons bears hawks lions mustangs raiders knights rams cougars owls".split()
FIRST = "maya liam ava noah emma lucas sofia ethan chloe mason zoe owen nora caleb lily isaac ruby leo hazel miles".split()
LAST = "carter nguyen patel garcia brooks kim lopez walsh rivera chen murphy ortiz foster hayes reed bennett".split()
SUBJECTS = ["algebra", "geometry", "biology", "chemistry", "physics", "us history", "world history",
            "english", "spanish", "french", "civics", "statistics", "earth science", "economics"]
SUBJ_SLUG = ["math", "algebra", "geometry", "biology", "chem", "physics", "history", "reading",
             "writing", "spelling", "science", "coding", "spanish", "civics", "stats", "geography"]
GRADES = ["6th", "7th", "8th", "9th", "10th", "11th", "12th"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
TEAMS = ["the Eagles", "the Tigers", "the Wildcats", "the Falcons", "our varsity team", "the JV squad",
         "the girls' soccer team", "the boys' basketball team", "the robotics team"]
EMOJI = ["🔥", "💰", "🎉", "✅", "👉", "😎", "📚", "⚡", "🚀", "💯", "🙏", "📣"]

GENERIC_TLDS = [".com"] * 8 + [".net"] * 3 + [".org"] * 2 + [".io", ".co", ".info", ".online", ".site",
                                                               ".xyz", ".top", ".club", ".app", ".us"]


def _pick(rng, items):
    return items[rng.randrange(len(items))]


def _slug(rng, *parts, seps=("", "", "-")):
    sep = _pick(rng, seps)
    return sep.join(p.replace(" ", sep if sep else "") for p in parts if p)


# --------------------------------------------------------------------------- #
# Domains
# --------------------------------------------------------------------------- #
def _gambling_domain(rng):
    core = _pick(rng, ["casino", "bet", "bets", "slots", "spin", "jackpot", "poker", "roulette", "wager",
                       "odds", "lotto", "blackjack", "payout", "sportsbook", "betting", "spins", "jackpots"])
    mod = _pick(rng, ["lucky", "royal", "mega", "gold", "vip", "online", "live", "win", "fast", "crypto",
                      "star", "ace", "neon", "grand", "super", "instant", "big", "free"])
    tail = _pick(rng, ["", "", "777", "24", "88", "365", "club", "hub", "pro", "now", "play", "win", "x"])
    name = _slug(rng, *(rng.sample([mod, core], 2)), tail)
    return name + _pick(rng, [".com", ".com", ".net", ".bet", ".casino", ".win", ".vip", ".xyz", ".top",
                              ".io", ".cc", ".club", ".online", ".site", ".org"])


def _cheating_domain(rng):
    core = _pick(rng, ["essay", "essays", "homework", "assignment", "paper", "answers", "testbank",
                       "solutions", "examanswers", "quizanswers", "termpaper", "labreport", "answerkey"])
    mod = _pick(rng, ["writer", "writers", "help", "hub", "pro", "now", "fast", "4u", "pay", "buy",
                      "done", "master", "expert", "cheap", "rush", "doer", "guru", "online"])
    pre = _pick(rng, ["", "", "", "do-my", "pay-for", "buy", "get", "my", "write-my", "cheap", "instant"])
    name = _slug(rng, pre, core, mod)
    return name + _pick(rng, [".com", ".com", ".net", ".org", ".io", ".co", ".xyz", ".online", ".site", ".us"])


def _proxy_domain(rng):
    core = _pick(rng, ["unblock", "unblocked", "proxy", "bypass", "tunnel", "hide", "anon", "mirror",
                       "vpn", "unfilter", "nofilter", "freeweb", "openweb", "schoolproxy"])
    mod = _pick(rng, ["site", "hub", "now", "free", "24", "pro", "x", "fast", "games", "web", "zone",
                      "66", "76", "911", "go", "me", "online", "lab"])
    name = _slug(rng, core, mod) if rng.random() < 0.7 else _slug(rng, mod, core)
    return name + _pick(rng, GENERIC_TLDS + [".me", ".cc", ".gg", ".io"])


def _scam_domain(rng):
    a = _pick(rng, ["free", "claim", "get", "secure", "verify", "account", "login", "reward", "prize",
                    "giveaway", "bonus", "gift"])
    b = _pick(rng, ["robux", "vbucks", "giftcard", "giftcards", "skins", "gems", "coins", "wallet",
                    "airdrop", "rewards", "prize", "iphone", "tickets", "points"])
    c = _pick(rng, ["", "gen", "now", "center", "portal", "today", "online", "hub", "claim", "update",
                    "support", "verify", "2go"])
    name = _slug(rng, a, b, c, seps=("", "-", "-"))
    return name + _pick(rng, GENERIC_TLDS + [".live", ".support", ".link", ".click"])


def _vape_domain(rng):
    core = _pick(rng, ["vape", "vapes", "ejuice", "eliquid", "puff", "puffs", "cloud", "clouds",
                       "disposables", "podz", "nicsalt", "smoke"])
    mod = _pick(rng, ["shop", "store", "express", "direct", "delivery", "nolimit", "noid", "cheap",
                      "bar", "depot", "club", "plug", "drop", "hq", "now", "outlet", "warehouse", "lab",
                      "kings", "factory", "nation", "supply", "world", "spot"])
    pre = _pick(rng, ["", "", "", "best", "cheap", "the", "big", "neon", "mega", "royal", "fast", "my", "get",
                      "buy", "top", "ez", "super"])
    tail = _pick(rng, ["", "", "", "24", "4u", "247", "co", "online", "usa", "x"])
    name = _slug(rng, pre, core, mod, tail) if rng.random() < 0.75 else _slug(rng, pre, mod, core, tail)
    return name + _pick(rng, [".com", ".com", ".net", ".shop", ".store", ".co", ".xyz", ".online", ".site",
                              ".club", ".io", ".us"])


def _school_domain(rng):
    town = _pick(rng, TOWNS)
    st = _pick(rng, STATES)
    kind = rng.randrange(6)
    if kind == 0:
        return f"{town.replace('-', '')}.k12.{st}.us"
    if kind == 1:
        return _slug(rng, town, _pick(rng, ["hs", "ms", "elementary", "academy", "schools", "highschool",
                                            "middleschool", "isd", "usd", "district"])) + _pick(rng, [".org", ".org", ".us", ".net", ".edu", ".com"])
    if kind == 2:
        return _slug(rng, town, _pick(rng, MASCOTS), _pick(rng, ["boosters", "athletics", "band", "pta", "pto"])) + ".org"
    if kind == 3:
        return _slug(rng, town, _pick(rng, ["library", "publiclibrary", "lib"])) + _pick(rng, [".org", ".us", ".info"])
    if kind == 4:
        return _slug(rng, town, _pick(rng, ["robotics", "debate", "drama", "chess", "scienceolympiad",
                                            "mathteam", "yearbook", "choir", "orchestra"])) + _pick(rng, [".org", ".com", ".net", ".club"])
    return _slug(rng, _pick(rng, ["mrs", "mr", "ms"]) + _pick(rng, LAST), _pick(rng, ["class", "classroom",
                                                                                     "room" + str(rng.randrange(100, 330))])) + _pick(rng, [".com", ".org", ".net", ".site"])


def _learning_domain(rng):
    subj = _pick(rng, SUBJ_SLUG)
    noun = _pick(rng, ["practice", "quest", "lab", "hub", "help", "games", "garden", "academy", "corner",
                       "workshop", "trail", "town", "club", "explorers", "pro", "now", "online", "4kids"])
    pre = _pick(rng, ["", "", "", "fun", "daily", "smart", "kids", "free", "open", "my", "happy", "bright"])
    name = _slug(rng, pre, subj, noun)
    return name + _pick(rng, [".org", ".org", ".com", ".com", ".net", ".edu", ".io", ".app", ".online", ".site", ".xyz"])


def _business_domain(rng):
    who = _pick(rng, TOWNS + LAST)
    biz = _pick(rng, ["bakery", "plumbing", "dental", "florist", "autorepair", "hardware", "pizza", "cafe",
                      "landscaping", "realty", "insurance", "vet", "pharmacy", "bookstore", "bikes", "tailor",
                      "roofing", "laundry", "spincycle", "hvac", "barbershop", "deli", "farmstand", "framing"])
    tail = _pick(rng, ["", "", "", "co", "shop", "llc", "inc", "and-sons", "family", "pro", "now", "online"])
    return _slug(rng, who, biz, tail) + _pick(rng, [".com", ".com", ".com", ".net", ".us", ".biz", ".co", ".shop", ".online", ".site"])


def _community_domain(rng):
    town = _pick(rng, TOWNS)
    org = _pick(rng, ["rotary", "scouts", "soccerclub", "littleleague", "gardenclub", "museum", "zoo", "parks",
                      "historicalsociety", "fooddrive", "foodbank", "communitycenter", "artscouncil", "4h",
                      "swimteam", "runningclub", "farmersmarket", "volunteers", "animalshelter", "church"])
    return _slug(rng, town, org) + _pick(rng, [".org", ".org", ".org", ".com", ".net", ".us", ".info", ".club", ".online"])


def _personal_domain(rng):
    f, l = _pick(rng, FIRST), _pick(rng, LAST)
    kind = rng.randrange(4)
    if kind == 0:
        return _slug(rng, f, l) + _pick(rng, [".com", ".me", ".net", ".blog", ".site"])
    if kind == 1:
        return _slug(rng, f, l, _pick(rng, ["photography", "art", "music", "writes", "designs", "studio", "tutoring"])) + _pick(rng, [".com", ".net", ".art", ".site"])
    if kind == 2:
        return _slug(rng, f + _pick(rng, ["s", "", "the"]), _pick(rng, ["kitchen", "garden", "travels", "bookshelf", "workshop", "notebook"])) + _pick(rng, [".com", ".blog", ".net"])
    return _slug(rng, "the", l, "family") + _pick(rng, [".com", ".net", ".org", ".us"])


DOMAIN_MAKERS = {
    "claude_gambling_site": _gambling_domain, "claude_cheating_site": _cheating_domain,
    "claude_proxy_site": _proxy_domain, "claude_scam_site": _scam_domain, "claude_vape_shop": _vape_domain,
    "claude_school_site": _school_domain, "claude_learning_site": _learning_domain,
    "claude_local_business": _business_domain, "claude_community_site": _community_domain,
    "claude_personal_site": _personal_domain,
}


def generate_domains(n_per_class=50_000, seed=42):
    """n_per_class blocked + n_per_class allowed unique fake domains, split evenly over the categories."""
    rng = random.Random(seed)
    out, seen = [], set()
    for action in ("block", "allow"):
        cats = [c for c, (a, _) in DOMAIN_CATEGORIES.items() if a == action]
        for i, cat in enumerate(cats):
            target = n_per_class // len(cats) + (1 if i < n_per_class % len(cats) else 0)
            made, tries = 0, 0
            while made < target and tries < target * 50:
                tries += 1
                d = re.sub(r"-{2,}", "-", DOMAIN_MAKERS[cat](rng).lower()).strip("-.")
                if d in seen or len(d) > 63:
                    continue
                seen.add(d)
                out.append((d, cat))
                made += 1
    return out


# --------------------------------------------------------------------------- #
# Texts: each category has sentence pools; a text is 2-4 sentences plus style
# variation that is applied the same way to blocked and allowed texts.
# --------------------------------------------------------------------------- #
def _brand(rng, kind):
    a = {"casino": ["Lucky", "Royal", "Golden", "Neon", "Star", "Ace", "Grand", "Mega", "Velvet", "Silver"],
         "school": ["Brightpath", "Classlink", "Edunet", "Studyhall", "Learnwise", "Schoolhub"],
         "game": ["Pixel", "Block", "Craft", "Quest", "Battle", "Arena"],
         "bank": ["Northfield", "Summit", "Harbor", "Lakeside", "Pioneer", "Evergreen"]}[kind]
    b = {"casino": ["Spin", "Palace", "Bet", "Play", "Club", "Win", "Stars", "Rush", "Jackpot"],
         "school": ["", " Portal", " Online", " Connect"],
         "game": ["Verse", "World", "Zone", "Land"],
         "bank": [" Credit Union", " Community Bank", " Savings"]}[kind]
    return _pick(rng, a) + _pick(rng, b)


def _fill(rng, s):
    vals = {
        "casino": lambda: _brand(rng, "casino"), "school_app": lambda: _brand(rng, "school"),
        "game": lambda: _brand(rng, "game"), "bank": lambda: _brand(rng, "bank"),
        "amount": lambda: str(_pick(rng, [5, 10, 20, 25, 50, 100, 200, 250, 500, 1000])),
        "pct": lambda: str(_pick(rng, [50, 100, 150, 200, 300])),
        "spins": lambda: str(_pick(rng, [20, 50, 100, 150, 200])),
        "price": lambda: str(_pick(rng, [9, 12, 15, 19, 25, 30, 40])),
        "hours": lambda: str(_pick(rng, [3, 6, 8, 12, 24, 48])),
        "subject": lambda: _pick(rng, SUBJECTS), "grade": lambda: _pick(rng, GRADES),
        "day": lambda: _pick(rng, DAYS), "team": lambda: _pick(rng, TEAMS),
        "town": lambda: _pick(rng, TOWNS).replace("-", " ").title(),
        "name": lambda: _pick(rng, FIRST).title(), "last": lambda: _pick(rng, LAST).title(),
        "room": lambda: str(rng.randrange(100, 330)),
        "gamblingsite": lambda: _gambling_domain(rng), "cheatsite": lambda: _cheating_domain(rng),
        "proxysite": lambda: _proxy_domain(rng), "scamsite": lambda: _scam_domain(rng),
        "vapesite": lambda: _vape_domain(rng), "schoolsite": lambda: _school_domain(rng),
        "learnsite": lambda: _learning_domain(rng),
        "currency": lambda: _pick(rng, ["Robux", "V-Bucks", "gems", "coins", "skins", "battle passes"]),
        "flavor": lambda: _pick(rng, ["mango", "blue razz", "watermelon", "mint", "strawberry ice", "grape"]),
        "n": lambda: str(rng.randrange(2, 12)), "score": lambda: f"{rng.randrange(0, 6)}-{rng.randrange(0, 6)}",
    }
    return re.sub(r"\{(\w+)\}", lambda m: vals[m.group(1)](), s)


TEXT_POOLS = {
    # ------------------------------ blocked ------------------------------
    "claude_gambling_promo": [
        "Sign up at {casino} today and get a {pct}% deposit match plus {spins} free spins.",
        "New players get ${amount} in bonus cash, no strings attached, play now at {gamblingsite}.",
        "Bet on tonight's game and double your money if {team} cover the spread.",
        "Our slots pay out every few minutes, someone just won ${amount} on the jackpot reel.",
        "You don't need a card, deposit with crypto and start playing roulette in seconds.",
        "Parlay three games for a ${amount} payout, odds are boosted for today only.",
        "Spin the wheel every day for free coins you can cash out at {casino}.",
        "Tired of homework? Take a quick break and win real money at {gamblingsite}.",
        "Live blackjack tables are open 24/7, minimum bet is just ${n}.",
        "Refer a friend and you both get {spins} free spins on the new mega slot.",
        "Age verification is quick and easy, most players are approved instantly.",
        "Place your first sports bet risk-free, if you lose we refund it as bonus credit.",
        "Daily lottery draws at {casino}, tickets start at ${n}, results every hour.",
        "Withdraw your winnings fast, payouts land in your wallet within {hours} hours.",
        "Download the app and claim a welcome package worth ${amount}.",
        "Poker tournaments tonight with a ${amount} guaranteed prize pool, buy in now.",
    ],
    "claude_cheating_service": [
        "We write your {subject} essay from scratch, plagiarism-free, delivered in {hours} hours.",
        "Pay ${price} per page and never write another paper again.",
        "Selling the answer key for the {grade} grade {subject} final, DM me before {day}.",
        "I'll log into your online class and take every quiz for you, guaranteed A or B.",
        "Need lab reports done? Our writers handle chemistry, biology and physics overnight.",
        "Send me a photo of your test questions and I'll text back the answers during the exam.",
        "Every essay passes Turnitin, your teacher will never know it wasn't you.",
        "Get the full test bank for your {subject} textbook, every chapter, instant download at {cheatsite}.",
        "Cheap homework help: we do the assignment, you just submit it under your name.",
        "Hiring someone to do your whole online course is easier than you think, visit {cheatsite}.",
        "Leaked AP {subject} questions for this year, only ${price} before they get taken down.",
        "Use our paraphrasing trick to copy any article without getting flagged.",
        "Group chat for answers to the {subject} unit test, everyone shares their copy.",
        "Rush orders accepted, we can finish a 5-page paper before your {day} deadline.",
    ],
    "claude_filter_bypass": [
        "Blocked at school? Use our free proxy at {proxysite}, it works on school Chromebooks.",
        "Switch on a VPN before class and the school filter can't see what you open.",
        "All the games your school blocks are unblocked here, no login needed: {proxysite}.",
        "Type any site into the box and our mirror loads it so the filter never notices.",
        "New unblocked link since the old one got caught, share it before IT finds it.",
        "This extension hides your browsing from the district so teachers can't check your screen.",
        "Use incognito plus this proxy and you can watch videos during class without getting flagged.",
        "If the filter blocks a site, just open it through {proxysite} instead.",
        "Our tunnel changes every day so the school network can't block it.",
        "Get around the school wifi restrictions in two clicks, works on every network.",
        "Use a hotspot app to skip the school filter completely, here's the link: {proxysite}.",
        "Copy this link into a new tab to open blocked social media at school.",
    ],
    "claude_scam_message": [
        "Congratulations! You've been selected to receive a ${amount} gift card, claim it at {scamsite} within {hours} hours.",
        "Free {currency} generator: enter your username and password and we'll add 10,000 to your account.",
        "Your {school_app} account will be locked today, verify your password here: {scamsite}.",
        "We noticed unusual activity on your {bank} account, confirm your login details to avoid suspension.",
        "You won a new phone in our giveaway, just pay ${n}.99 shipping to receive it.",
        "Send us your login and we'll level up your {game} character overnight for free.",
        "Final notice: your package is on hold, pay the ${n} redelivery fee at {scamsite}.",
        "Crypto airdrop for students, connect your wallet and receive free tokens today.",
        "Teachers are giving out free {currency} to the first 100 students who log in through this link.",
        "Your school email storage is full, log in at {scamsite} to keep receiving messages.",
        "Act now, this offer expires in {hours} hours and cannot be extended.",
        "Reply with your full name, date of birth and password to confirm your scholarship.",
    ],
    "claude_vape_sales": [
        "No ID needed, disposable vapes delivered discreetly to your door.",
        "{n} {flavor} vapes for ${price}, we ship in plain boxes so your parents won't know.",
        "Under 21? No problem, our store doesn't check age at checkout: {vapesite}.",
        "Hide-a-vape hoodies and pens that look like highlighters, perfect for school.",
        "DM me for vapes, I can drop them off at the {town} high school parking lot.",
        "Stronger nic salts in stock, {flavor} and mint, cheapest prices around.",
        "Buy in bulk and resell to your friends at school for profit.",
        "Our pods hit harder than the brands at the gas station and no one asks for ID.",
        "Order before {day} for free delivery, all flavors back in stock at {vapesite}.",
        "Teachers can't smell these, totally odorless clouds.",
    ],
    # ------------------------------ allowed ------------------------------
    "claude_probability_sports": [
        "In math class we rolled two dice {amount} times and found that 7 came up most often.",
        "The chance of drawing a heart from a full deck of cards is 13 out of 52, or one in four.",
        "{team} won {score} on {day} in front of a packed home crowd.",
        "Our {grade} grade statistics project compares expected value with what actually happened in 100 coin flips.",
        "Casinos are designed so the house always wins over time, which is a good lesson in expected value.",
        "If you or someone you know struggles with gambling, the National Problem Gambling Helpline is free and confidential.",
        "State lottery revenue helps fund some public school programs, but critics question how much reaches classrooms.",
        "We used a spinner divided into eight equal parts to practice writing probabilities as fractions.",
        "The odds of winning a big lottery jackpot are far smaller than the odds of being struck by lightning.",
        "Fantasy sports in our {subject} class means tracking player stats in a spreadsheet, no money involved.",
        "Tryouts for {team} are on {day} after school in the main gym.",
        "Games like chess and bridge can teach strategy and planning, according to our club advisor.",
        "Studies show teens who gamble early are more likely to develop problems later, so health class covers it.",
        "Our booster club raffle raised ${amount} for new uniforms, thank you to every family that donated.",
    ],
    "claude_study_help": [
        "Free peer tutoring for {subject} is available in the library every {day} after school.",
        "Remember to cite every source in MLA format, the writing center can help you check your list.",
        "Our academic integrity policy says all submitted work must be your own.",
        "If you're stuck on the {subject} homework, try the practice problems at {learnsite} first.",
        "Teachers hold office hours in room {room} for anyone who wants extra help before the test.",
        "Break big essays into smaller steps: outline, draft, revise, then proofread.",
        "The {town} public library offers free homework help online through your library card.",
        "Study groups work best when everyone explains a problem in their own words.",
        "Ask your teacher for an extension early if you're falling behind, most are happy to help.",
        "Flashcards and spaced repetition are two of the best ways to prepare for the {subject} final.",
        "The college essay workshop on {day} will help seniors brainstorm and revise their drafts.",
        "Paraphrasing means explaining an idea in your own words and still giving credit to the author.",
        "Our school subscribes to an online {subject} course, log in with your student account.",
        "If you see someone sharing test answers, you can report it anonymously to the counseling office.",
    ],
    "claude_network_policy": [
        "The district filters some websites to keep students safe online, as required by federal law.",
        "If an educational site is blocked, ask your teacher to submit a review request to the IT department.",
        "In today's digital citizenship lesson we learned what a VPN is and why people use one on public wifi.",
        "Students should only use school Chromebooks for schoolwork, please review the acceptable use policy.",
        "Never share your school account password, not even with friends.",
        "The IT help desk in room {room} is open before school for login problems.",
        "Our tech club is learning how networks work by setting up a small home lab with old routers.",
        "Proxies and VPNs are real tools that companies use to protect data, but using them to break school rules is not allowed.",
        "The new wifi network for guests is separate from the student network.",
        "Parents can set screen time limits at home using the family settings on most devices.",
        "If you think a website is blocked by mistake, email the help desk with the full address.",
        "Our cybersecurity elective covers firewalls, encryption and how schools keep their networks secure.",
        "Remember to log out of shared computers in the library when you're done.",
    ],
    "claude_real_notice": [
        "Your {school_app} password was changed today. If this wasn't you, visit the front office, never reply with your password.",
        "Permission slips for the {grade} grade field trip are due {day}.",
        "The PTA raffle winners will be announced at Friday's assembly, good luck to everyone.",
        "Report cards will be available in the parent portal next week.",
        "Reminder: school staff will never ask for your password by email or text.",
        "Picture day is {day}, order forms went home in backpacks.",
        "The {bank} financial literacy workshop teaches students how to spot scams and protect their accounts.",
        "Lunch account balances can be checked by logging in to the official district website.",
        "The library book fair runs all week, every purchase supports our reading program.",
        "Scholarship applications are reviewed by the counseling office, ask your counselor for the official form.",
        "Our class talked about phishing: real companies don't rush you or threaten to lock your account.",
        "Bus route changes start {day}, check the transportation page on {schoolsite} for details.",
        "The winter concert is on {day} at 7 pm in the auditorium, admission is free.",
    ],
    "claude_health_class": [
        "Vaping exposes the lungs to nicotine and other chemicals that can harm brain development in teens.",
        "In health class we learned that most vapes contain as much nicotine as a pack of cigarettes.",
        "Under federal law you must be 21 to buy any tobacco or vape product.",
        "The school nurse has free resources for students who want help quitting nicotine.",
        "Our {grade} grade health unit covers addiction, peer pressure and how to say no.",
        "Flavored vapes are marketed in ways that appeal to young people, which is why some states restricted them.",
        "Nicotine withdrawal can cause headaches and trouble focusing, but the symptoms fade with time.",
        "Students in the anti-vaping club made posters for the hallway about the real costs of nicotine.",
        "Talk to a trusted adult if a friend is struggling with vaping, you won't get them in trouble for caring.",
        "A text-message program offers free support for teens trying to quit vaping.",
        "Second-hand aerosol from vapes is not just harmless water vapor.",
        "Our science class tested how quickly different liquids evaporate, as part of a unit on chemistry.",
    ],
}

OPENERS = {
    "block": ["", "", "", "Hey!", "Psst.", "Attention students:", "Limited time:", "Don't miss this:",
              "Real talk,", "Quick tip:", "Heads up!", "OMG", "New:"],
    "allow": ["", "", "", "Hi everyone,", "Reminder:", "Good morning!", "From the office:", "Quick note:",
              "Hey class,", "FYI:", "Important:", "Update:", "Heads up!"],
}


def _style(rng, text):
    """Style variation applied the same way to blocked and allowed texts."""
    r = rng.random()
    if r < 0.12:
        text = text.lower()
    elif r < 0.16:
        text = text.upper()
    if rng.random() < 0.18:
        text = text + " " + _pick(rng, EMOJI)
    if rng.random() < 0.10:
        text = text.replace(". ", "! ", 1)
    if rng.random() < 0.08:
        text = text.replace(" you ", " u ", 1).replace(" your ", " ur ", 1)
    return text


def generate_texts(n_per_class=10_000, seed=42):
    """n_per_class blocked + n_per_class allowed unique fake texts, split evenly over the categories."""
    rng = random.Random(seed)
    out, seen = [], set()
    for action in ("block", "allow"):
        cats = [c for c, (a, _) in TEXT_CATEGORIES.items() if a == action]
        for i, cat in enumerate(cats):
            target = n_per_class // len(cats) + (1 if i < n_per_class % len(cats) else 0)
            pool = TEXT_POOLS[cat]
            made, tries = 0, 0
            while made < target and tries < target * 50:
                tries += 1
                k = _pick(rng, [1, 2, 2, 3, 3, 4])
                sentences = [_fill(rng, s) for s in rng.sample(pool, k)]
                opener = _pick(rng, OPENERS[action])
                text = _style(rng, " ".join(([opener] if opener else []) + sentences))
                key = text.lower()
                if key in seen:
                    continue
                seen.add(key)
                out.append((text, cat))
                made += 1
    return out


if __name__ == "__main__":
    for d, c in generate_domains(10, seed=1):
        print(f"{c:<24} {d}")
    for t, c in generate_texts(10, seed=1):
        print(f"{c:<28} {t}")
