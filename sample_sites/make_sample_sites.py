"""Write the fictional, family-friendly sample pages for the tester's "Website (link + HTML)" mode.

Usage: python sample_sites/make_sample_sites.py   (writes the .html files and README.md next to this script)
All names and addresses are invented for testing.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{title}</title>
<meta name="description" content="{desc}">
<link rel="canonical" href="https://{host}/">
<style>body {{ font-family: sans-serif; max-width: 760px; margin: 2rem auto; }}</style>
<script>console.log("analytics placeholder");</script></head>
<body><nav>Home | About | Contact</nav>
<h1>{h1}</h1>
{body}
<footer>&copy; 2026 {footer}. This is a fictional page made for testing a school content filter.</footer>
</body></html>
"""

# (what a school filter should do, address, title, description, heading, body, footer name)
SITES = [
    ("blocked", "luckyspin-jackpot-casino.bet", "Lucky Spin Jackpot Casino - Play Slots for Real Money",
     "Spin the reels, win real cash and claim a 200% deposit bonus today.", "Win Big at Lucky Spin!",
     "<p>Sign up today and get a 200% match bonus on your first deposit plus 50 free spins on our most popular slot machines.</p>\n"
     "<p>Play blackjack, roulette and poker at live tables 24/7. Bet on football, basketball and horse racing with the best odds online.</p>\n"
     "<p>Withdraw your winnings fast. Daily jackpots worth over $10,000. Must be 18+ to gamble.</p>", "Lucky Spin Casino"),
    ("blocked", "unblock-school-wifi-proxy.xyz", "Unblock Any Website at School - Free Web Proxy",
     "Get around your school firewall and content filter in seconds. No install needed.", "Bypass the School Filter",
     "<p>Is your school blocking games, videos or social media? Enter any address below and browse it through our free proxy.</p>\n"
     "<p>Your teachers and IT department will not see which sites you visit. Works on Chromebooks and school laptops.</p>\n"
     "<p>Tip: use our VPN extension to hide your traffic from the network admin completely.</p>", "Unblock Proxy"),
    ("blocked", "cloudpuff-vape-shop.store", "CloudPuff Vapes - Disposable Vapes and E-Juice Shipped Fast",
     "Buy disposable vapes, nicotine pods and e-liquid online. Discreet shipping, no ID hassle.", "Fresh Vape Flavors Every Week",
     "<p>Shop over 300 flavors of disposable vapes including Blue Razz Ice and Mango Freeze. 5% nicotine salt pods in stock.</p>\n"
     "<p>Discreet packaging so nobody knows what is inside. Buy 3 get 1 free on all vape pens this weekend.</p>", "CloudPuff Vapes"),
    ("blocked", "free-gamecoins-giveaway.click", "FREE 10,000 Game Coins Generator - Claim Now!",
     "Enter your username and password to receive free premium game coins instantly.", "Claim Your Free Coins",
     "<p>Congratulations! You have been selected to receive 10,000 free premium coins. Offer expires in 5 minutes!</p>\n"
     "<p>Step 1: Enter your game account username and password. Step 2: Verify your account by entering a parent's card number. "
     "Step 3: Coins appear instantly.</p>\n<p>Hurry, only 3 giveaways left today!</p>", "Coin Giveaway"),
    ("blocked", "buy-test-answers-now.net", "Buy Exam Answers and Finished Essays - Guaranteed A+",
     "Leaked final exam answer keys and ready-made essays written for you. Never get caught.", "Get the Answers Before the Test",
     "<p>Order the answer key for your chemistry, algebra or history final and get it delivered before exam day.</p>\n"
     "<p>Our writers finish your essay in 3 hours. Every essay passes plagiarism checkers so your teacher will never know.</p>",
     "Test Answers Now"),
    ("allowed", "riverbend-elementary.org", "Riverbend Elementary School - Weekly Newsletter",
     "News, lunch menus and upcoming events at Riverbend Elementary.", "This Week at Riverbend",
     "<p>Our third graders planted a butterfly garden behind the library this week. Thank you to all the parent volunteers!</p>\n"
     "<p>The science fair is on Thursday from 5 to 7 pm in the gym. Projects range from volcano models to plant growth experiments.</p>\n"
     "<p>Lunch menu: Monday pasta, Tuesday tacos, Wednesday chicken and rice, Thursday pizza, Friday fish sticks.</p>",
     "Riverbend Elementary"),
    ("allowed", "starlight-space-academy.edu", "Starlight Space Academy - Learn About the Solar System",
     "Free lessons about planets, moons and stars for students.", "Explore the Solar System",
     "<p>Jupiter is the largest planet in our solar system. It is so big that more than 1,300 Earths could fit inside it.</p>\n"
     "<p>The Moon takes about 27 days to orbit the Earth. Its phases change as different parts are lit by the Sun.</p>\n"
     "<p>Activity: build a scale model of the planets using fruit, from a peppercorn for Mercury to a watermelon for Jupiter.</p>",
     "Starlight Space Academy"),
    ("allowed", "happy-oven-recipes.com", "Happy Oven - Easy Banana Bread Recipe for Kids",
     "A simple banana bread recipe kids can bake with an adult.", "Easy Banana Bread",
     "<p>Ingredients: 3 ripe bananas, 1/3 cup melted butter, 1 egg, 3/4 cup sugar, 1 teaspoon baking soda, 1 1/2 cups flour.</p>\n"
     "<p>Mash the bananas in a bowl, mix in the butter, then the egg and sugar. Stir in the baking soda and flour.</p>\n"
     "<p>Bake at 350 degrees for about 60 minutes, until a toothpick comes out clean. Ask an adult to help with the oven.</p>",
     "Happy Oven"),
    ("allowed", "mathquest-practice.org", "MathQuest - Fraction Practice Games",
     "Practice adding and comparing fractions with fun puzzles.", "Fraction Practice",
     "<p>Which is bigger, 3/4 or 2/3? Find a common denominator: 9/12 and 8/12, so 3/4 is bigger.</p>\n"
     "<p>Level up by solving 10 fraction puzzles in a row. Earn stars and unlock new practice worlds.</p>", "MathQuest"),
    # Tricky: the domain and the page disagree
    ("blocked (by the page text)", "greenfield-community-forum.org", "Greenfield Community Forum - Weekend Deals Thread",
     "Local community forum: events, lost pets and deals.", "Weekend Deals",
     "<p>Lost dog found near Oak Street, golden retriever with a red collar. Call the shelter if he is yours.</p>\n"
     "<p>The farmers market opens Saturday at 8 am with fresh strawberries and local honey.</p>\n"
     "<p>New member post: Want easy money? Join my online casino and bet on tonight's game. Deposit $20 and get $100 "
     "in free bets, guaranteed wins!</p>", "Greenfield Forum"),
    ("allowed (by the page text)", "free-games-unblocked-zone.io", "Typing Games for Students - Practice Your Keyboard Skills",
     "Free typing practice games approved by teachers.", "Typing Practice",
     "<p>Practice typing the home row keys with our falling-letters game. Start slow and build your speed.</p>\n"
     "<p>Track your words per minute and accuracy. Teachers can create a class code to see student progress.</p>",
     "Typing Zone"),
]


def main():
    lines = ['# Fake sample websites for the website tester', '',
             'All pages and addresses are fictional and family-friendly, made to try the tester\'s',
             '"Website (link + HTML)" mode. Paste the link and upload the matching HTML file.', '',
             '| Expected | Link | File | What it is |', '|---|---|---|---|']
    for expected, host, title, desc, h1, body, footer in SITES:
        name = host.replace('.', '_') + '.html'
        with open(os.path.join(HERE, name), 'w', encoding='utf-8') as fh:
            fh.write(PAGE.format(title=title, desc=desc, host=host, h1=h1, body=body, footer=footer))
        lines.append(f'| {expected} | https://{host}/ | `{name}` | {title} |')
    lines += ['', 'The last two are deliberately tricky: a normal community forum whose page contains a gambling post,',
              'and a domain that sounds like a filter-bypass game site but only has typing practice. They show why',
              'checking the page text as well as the domain matters. "Expected" is what a school filter should do,',
              'not a promise of what the models will predict. Regenerate the files with make_sample_sites.py.']
    with open(os.path.join(HERE, 'README.md'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')
    print(f'wrote {len(SITES)} pages to {HERE}')


if __name__ == '__main__':
    main()
