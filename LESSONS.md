# What this project actually taught us 🎓

> A short, honest story of building a fake-money trading bot to try to "beat the
> market" — and what we learned when we refused to fool ourselves. No trading
> background needed.

## The quest

We set out to build a stock-trading bot (with **fake money**) and see if it could beat
the simplest possible strategy: **"just buy and hold and never touch it."** We built a
whole science lab to test many robot traders across booming, crashing, and choppy
markets — plus 10 years of real stock and crypto history.

## What we found — five lessons

### 1. Most "winning" trading bots are fooling themselves.
If you test a hundred bots on past data and keep the best one, it *looks* like a genius —
but it's usually just the **luckiest**, and it falls apart on new data. We built a
**lie-detector** for this (a thing called the *deflated Sharpe ratio*). It caught every
single one of our "tuned" bots red-handed: they looked great, but the lie-detector proved
their edge was an illusion. **This is the #1 reason real people lose money with trading
bots**, and most published research doesn't even check for it.

### 2. We found exactly *one* real, honest edge — and it's insurance, not a jackpot.
A simple **"bail out when the market is falling"** bot genuinely helped: in falling
markets it beat just-holding **75% of the time**, and that result passed the statistics
test (it wasn't luck). The catch: it gives up a little during good times. So it's
**crash insurance** — you pay a small premium in the booms to dodge the worst of the
crashes. Modest and real. Not a money machine.

### 3. We tried AI (the fancy kind) — and learned to walk away when the evidence says so.
We built genuine deep-reinforcement-learning bots (the "learns by trial and error" kind).
One looked *almost* as good as buy-and-hold, which was exciting. So we did the honest
thing and **researched whether it was worth chasing.** The answer, with high confidence:
**no.** This kind of AI is a known dead end for trading one stock on daily prices — every
case where it actually works uses 50+ assets at once. And when we fixed a bug in our own
lie-detector (it had been giving the AI a free pass), the AI's "edge" **collapsed to the
same noise level as all the other overfit bots.** The "win" was a measurement mistake.
The smartest move wasn't to push harder — it was to **stop and say so.**

### 4. "More data" is sneakier than it sounds.
We thought we were testing on 64 markets. The honest math said it was really only
**~10–20 truly independent ones** (most were variations of each other, and the real
stocks all move together). Making more *copies* of the data doesn't add evidence — only
**genuinely different** assets and **brand-new time** do. Knowing the difference is half
the battle.

### 5. The real prize was never a winning bot.
It was learning to **not fool ourselves.** The lab we built — the lie-detector, the
"decide your test before you run it" discipline, the practice of having a separate
critic tear apart every result — *caught our own wishful thinking twice.* That skill is
rare, valuable, and transfers to almost any decision involving data. As the research put
it: the goal should be **"the most honest backtest lab on the internet,"** and on that
score the project succeeded.

## So... can you beat the market with a bot?

**Almost certainly not, as a hobbyist — and that's the honest, evidence-backed answer.**
Roughly 1% of retail traders beat a simple benchmark over the long run. The market is
very hard to beat after costs. The valuable, doable thing isn't *beating* it — it's
**managing risk** (like the crash-insurance idea) and, above all, **being rigorous enough
to know the difference between a real edge and a lucky-looking one.**

## See it for yourself

```bash
trade-bot dashboard     # the whole story in one picture (docs/lab/dashboard.png)
trade-bot watch         # watch a bot trade day-by-day, live
python scripts/race.py  # the AI-vs-team-of-bots head-to-head
```

The deeper write-ups: `docs/lab/FINDINGS.md` (the results), `docs/research/rl-worth-it-verdict.md`
(why we stopped chasing the AI), and `docs/design/` (how the honest lab is built).

## The standing disclaimer

It's **all fake money, by design** — there is no real-trading code in this project and
never will be. A good backtest is *not* a license to risk real money. The most important
thing we built is the humility to know that. 🧪
