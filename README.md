# PickNote

**[한국어](README.ko.md)** · English

A ban/pick helper for League of Legends **Solo/Duo, Iron–Platinum**, and an assistant that gives feedback from your own match stats.
It's built to run on your own PC — don't run it on shared or public computers, where your API key and accounts could leak.

While you're in champion select, it reads the draft from your client and shows which champions
give your team the best win rate in your role — and *why* (champion strength, synergy with allies, counters against enemies).

- Learned from about **3.7 million real KR ranked games** (Iron–Platinum, patches 16.15–16.24), not a tier list
- Works with a **partial draft** — first pick, one enemy revealed, anything in between
- Reads the client **read-only**. It never picks or bans for you, and doesn't touch spells or runes
- The **WHAT IF** button shows two what-ifs:
  - **My champions** — the highest and lowest teams you can build with your top 3 and champion pool in all five roles, plus your best and worst pairs.
  - **If pros played it** — your last 20 drafts, unchanged, re-scored by a model trained on pro games plus Master+ solo queue, showing where the result would have flipped. Post-game feedback gets the same one-line verdict (the Korean voice pack adds a meme shout; English is text only).
- The **🎲 I'm Feeling Lucky** button under the champion grid draws one champion used in your role at random. Every champion is equally likely — it's for fun, not a recommendation — and the win rate in the current draft is shown next to it
- The **Quiz** button opens the [draft practice quiz](https://kygmin.com/playhouse/picknote-quizzes/) in a popup: guess the winners of real matches from their drafts and try to beat the PickNote model. No install or login needed
- Korean / English UI
- Korea by default. If you play on another server, pick it during setup

## Quick start (Windows)

1. Download the latest **Source code (zip)** from [Releases](https://github.com/taejogmin/PickNote/releases) and **extract it** (right-click → Extract All).
2. Double-click **`0_Setup.cmd`**. It installs Python and everything else inside the folder — no separate Python install needed. Pick your language and server (Enter = Korea).
3. Double-click **`3_Open.cmd`**. The app opens in your browser. Start a game and enter champion select — the draft fills in on its own.

That's all you need for recommendations. The steps below are optional.

| File | What it does |
|---|---|
| `0_Setup.cmd` | First time only. Installs Python + packages, language, server |
| `1_ApiKey.cmd` | Opens the Riot developer site and Notepad so you can paste your API key |
| `2_Collect.cmd` | Collects new games from your server (needs an API key). Leave it running |
| `3_Open.cmd` | Opens the app |
| `4_MyRecord.cmd` | Opens Notepad for your Riot ID(s), then downloads your games for the **My record** page |
| `Update.cmd` | New app version (asks first) · retrains on new games · refreshes your record |
| `Settings.cmd` | Change language or server |
| `Status.cmd` | How much has been collected, whether your key still works |
| `advanced\` | High-tier collection, autostart at sign-in, forced retrain, hexagon baselines |

### API key (for collecting and *My record*)

Collecting games and downloading your own record need a free **Riot development API key**.
Run `1_ApiKey.cmd`: sign in at developer.riotgames.com, press *Regenerate API Key*, and paste the `RGAPI-…` key into the Notepad window that opens.
Development keys expire every 24 hours. The collector doesn't stop when the key expires — paste a new one and it carries on.

### My record and servers

`4_MyRecord.cmd` opens Notepad. Write your Riot ID (`Name#Tag`), one per line, and save.
For an account on a different server than your setting, add `@server` after it, e.g. `Name#EUW @euw1`.

Server codes: `kr` `jp1` `na1` `br1` `la1` `la2` `euw1` `eun1` `tr1` `ru` `me1` `oc1` `sg2` `tw2` `vn2`

### Keeping it fresh

Run `Update.cmd` now and then. It:

1. checks for a new version and **asks before installing** (your key, accounts, data and models are kept),
2. **retrains** once you've collected enough games — if the new model scores worse than the current one, the current one is kept,
3. downloads new games for the accounts in `my_accounts.txt`.

**When does it retrain?** Raw match data isn't shared (see *Data and privacy*), so you start with the bundled model.
Once you've collected **300,000 games** it trains on them for the first time, then again every 30,000 new games (10,000 on a new patch).
A development key collects about 50,000 games a day.

**Requirements:** retraining needs **8 GB of RAM or more** (16 GB is comfortable). On ~2 million games it took 16–17 minutes and peaked at about 5.2 GB. Recommendations alone need very little.

**Other servers:** the bundled model was trained on Korean games. On another server, the app uses it until you've collected 300,000 games there, and says so at the top of the screen.

### Voice briefing (optional voice pack)

With the client connected, the app can also help around the game itself:

- **Pick briefing** — on your pick turn it reads the top recommendations; once picks are locked, your expected win rate, power curve and your record against your lane opponent
- **Today's goal** — one stat to aim for (your role's average one tier up), shown at the top and in the *Goal* tab of *My record*
- **Loading screen** — all ten players' recent form, streaks and mains in a table
- **Post-game feedback** — what went well and what to improve, from the timeline of the game you just played
- **Tilt and friends** — a heads-up after a losing streak or a long session, and your record with friends in your party

Everything is shown on screen. The spoken part needs a separate voice pack for your language (English or Korean) — `Update.cmd` offers to download it (it goes to `data/voice/`).
Without the pack the voice controls are hidden and everything else still works.
Turn on **Auto** next to the 🔊 button to have it speak on its own; browsers block sound until you click the page once. Set the volume with the slider right next to it.

## How it works

[docs/how-it-works.md](docs/how-it-works.md) (Korean) · the full list of endpoints it calls: [docs/api-usage.md](docs/api-usage.md)

In short: a factorization-machine model over (champion, position) slots, with separate vectors for ally synergy and enemy counters,
validated on the most recent 8 days of games it never trained on.

## Data and privacy

- **Raw match data and player information are not published.** The [web quiz](https://kygmin.com/playhouse/picknote-quizzes/) shows only the champions, result, patch and date of some matches — no names, player IDs or match IDs. The app ships the model trained on those games (aggregate values); everyone collects games with their own key.
- Pro match data for *If pros played it* comes from [Oracle's Elixir](https://oracleselixir.com). The app ships only the champion-strength values trained on those games and Master+ solo queue (`models/pro.*`, aggregate values).
- Collected games stay in `data/` on your PC.
- *My record* stays in `data/me.db` on your PC. Other players' names and IDs are removed before saving; teammates are kept only as a salted hash so repeat duos can be recognized.
- Your API key stays in `.env` on your PC and is only sent to Riot.
- The loading-screen table reads other players' recent games from your client while the game loads; nothing about them is saved.

## License

[MIT](LICENSE)

PickNote isn't endorsed by Riot Games and doesn't reflect the views or opinions of Riot Games or anyone officially involved in producing or managing Riot Games properties. Riot Games, and all associated properties are trademarks or registered trademarks of Riot Games, Inc.
