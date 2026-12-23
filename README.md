<p align="center">
  <a href="" rel="noopener">
 <img width=200px height=200px src="assets/logo.svg" alt="logo"></a>
</p>

<h3 align="center">Zotero-arXiv-Daily</h3>

<div align="center">

  [![Status](https://img.shields.io/badge/status-active-success.svg)]()
  ![Stars](https://img.shields.io/github/stars/TideDra/zotero-arxiv-daily?style=flat)
  [![GitHub Issues](https://img.shields.io/github/issues/TideDra/zotero-arxiv-daily)](https://github.com/TideDra/zotero-arxiv-daily/issues)
  [![GitHub Pull Requests](https://img.shields.io/github/issues-pr/TideDra/zotero-arxiv-daily)](https://github.com/TideDra/zotero-arxiv-daily/pulls)
  [![License](https://img.shields.io/github/license/TideDra/zotero-arxiv-daily)](/LICENSE)
  [<img src="https://api.gitsponsors.com/api/badge/img?id=893025857" height="20">](https://api.gitsponsors.com/api/badge/link?p=PKMtRut1dWWuC1oFdJweyDSvJg454/GkdIx4IinvBblaX2AY4rQ7FYKAK1ZjApoiNhYEeduIEhfeZVIwoIVlvcwdJXVFD2nV2EE5j6lYXaT/RHrcsQbFl3aKe1F3hliP26OMayXOoZVDidl05wj+yg==)

</div>

---

<p align="center"> Recommend new arxiv papers of your interest daily according to your Zotero library.
    <br> 
</p>

> [!IMPORTANT]
> Please keep an eye on this repo, and merge your forked repo in time when there is any update of this upstream, in order to enjoy new features and fix found bugs.

## 🧐 About <a name = "about"></a>

> Track new scientific researches of your interest by just forking (and staring) this repo!😊

*Zotero-arXiv-Daily* finds arxiv papers that may attract you based on the context of your Zotero library, and then sends the result to your mailbox📮. It can be deployed as Github Action Workflow with **zero cost**, **no installation**, and **few configuration** of Github Action environment variables for daily **automatic** delivery.

## ✨ Features
- Totally free! All the calculation can be done in the Github Action runner locally within its quota (for public repo).
- AI-generated TL;DR for you to quickly pick up target papers.
- Affiliations of the paper are resolved and presented.
- Links of PDF and code implementation (if any) presented in the e-mail.
- Share the same daily digest with multiple recipients without exposing the recipient list.
- List of papers sorted by relevance with your recent research interest.
- Fast deployment via fork this repo and set environment variables in the Github Action Page.
- Support LLM API for generating TL;DR of papers.
- Ignore unwanted Zotero papers using gitignore-style pattern.

## 📷 Screenshot
![screenshot](./assets/screenshot.png)

## 🚀 Usage
### Quick Start
1. Fork (and star😘) this repo.
![fork](./assets/fork.png)

2. Set Github Action environment variables.
![secrets](./assets/secrets.png)

Below are all the secrets you need to set. They are invisible to anyone including you once they are set, for security.

| Key | Required | Type |Description | Example |
| :--- | :---: | :---  | :---  | :--- |
| ZOTERO_ID | ✅ | str  | User ID of your Zotero account. **User ID is not your username, but a sequence of numbers**Get your ID from [here](https://www.zotero.org/settings/security). You can find it at the position shown in this [screenshot](https://github.com/TideDra/zotero-arxiv-daily/blob/main/assets/userid.png). | 12345678  |
| ZOTERO_KEY | ✅ | str  | An Zotero API key with read access. Get a key from [here](https://www.zotero.org/settings/security).  | AB5tZ877P2j7Sm2Mragq041H   |
| ARXIV_QUERY | ✅ | str  | The categories of target arxiv papers. Use `+` to concatenate multiple categories. The example retrieves papers about AI, CV, NLP, ML. Find the abbr of your research area from [here](https://arxiv.org/category_taxonomy).  | cs.AI+cs.CV+cs.LG+cs.CL |
| SMTP_SERVER | ✅ | str | The SMTP server that sends the email. I recommend to utilize a seldom-used email for this. Ask your email provider (Gmail, QQ, Outlook, ...) for its SMTP server| smtp.qq.com |
| SMTP_PORT | ✅ | int | The port of SMTP server. | 465 |
| SENDER | ✅ | str | The email account of the SMTP server that sends you email. | abc@qq.com |
| SENDER_PASSWORD | ✅ | str | The password of the sender account. Note that it's not necessarily the password for logging in the e-mail client, but the authentication code for SMTP service. Ask your email provider for this.   | abcdefghijklmn |
| RECEIVER | ✅ | str | One or more e-mail addresses that receive the same paper list. Separate addresses with commas, semicolons, or newlines. Recipients are delivered privately via the SMTP envelope, so the list is not exposed in the message headers. | abc@outlook.com, colleague@example.com |
| MAX_PAPER_NUM | | int | The maximum number of the papers presented in the email. This value directly affects the execution time of this workflow, because it takes about 70s to generate TL;DR for one paper. `-1` means to present all the papers retrieved. | 50 |
| SEND_EMPTY | | bool | Whether to send an empty email even if no new papers today. | False |
| USE_LLM_API | | bool | Whether to use the LLM API in the cloud or to use local LLM. If set to `1`, the API is used. Else if set to `0`, the workflow will download and deploy an open-source LLM. Default to `0`. | 0 |
| OPENAI_API_KEY | | str | API Key when using the API to access LLMs. You can get FREE API for using advanced open source LLMs in [SiliconFlow](https://cloud.siliconflow.cn/i/b3XhBRAm). | sk-xxx |
| OPENAI_API_BASE | | str | API URL when using the API to access LLMs. If not filled in, the default is the OpenAI URL. | https://api.siliconflow.cn/v1 |
| MODEL_NAME | | str | Model name when using the API to access LLMs. If not filled in, the default is gpt-4o. Qwen/Qwen2.5-7B-Instruct is recommended when using [SiliconFlow](https://cloud.siliconflow.cn/i/b3XhBRAm). | Qwen/Qwen2.5-7B-Instruct |

There are also some public variables (Repository Variables) you can set, which are easy to edit.
![vars](./assets/repo_var.png)

| Key | Required | Type | Description | Example |
| :--- | :---  | :---  | :--- | :--- |
| ZOTERO_IGNORE | | str | Gitignore-style patterns marking the Zotero collections that should be ignored. One rule one line. Learn more about [gitignore](https://git-scm.com/docs/gitignore). | AI Agent/<br>**/survey<br>!LLM/survey |
| REPOSITORY | | str | The repository that provides the workflow. If set, the value can only be `TideDra/zotero-arxiv-daily`, in which case, the workflow always pulls the latest code from this upstream repo, so that you don't need to sync your forked repo upon each update, unless the workflow file is changed. | `TideDra/zotero-arxiv-daily` |
| REF | | str | The specified ref of the workflow to run. Only valid when REPOSITORY is set to `TideDra/zotero-arxiv-daily`. Currently supported values include `main` for stable version, `dev` for development version which has new features and potential bugs. | `main` |
| LANGUAGE | | str | The language of TLDR; Its value is directly embeded in the prompt passed to LLM | Chinese |

That's all! Now you can test the workflow by manually triggering it:
![test](./assets/test.png)

> [!NOTE]
> The Test-Workflow Action is the debug version of the main workflow (Send-emails-daily), which always retrieve 5 arxiv papers regardless of the date. While the main workflow will be automatically triggered everyday and retrieve new papers released yesterday. There is no new arxiv paper at weekends and holiday, in which case you may see "No new papers found" in the log of main workflow.

Then check the log and the receiver email after it finishes.

To share the digest, keep `RECEIVER` as a GitHub Actions secret and append additional addresses there, for example `you@example.com, colleague@example.com`. Do not commit recipient addresses into the public repository.

The production workflow prepares the digest before 08:00 Asia/Taipei and publishes no earlier than 08:00, with best-effort GitHub Actions scheduling and automatic recovery. See **Daily delivery and Pages recovery** below.

### Local Running
Supported by [uv](https://github.com/astral-sh/uv), this workflow can easily run on your local device if uv is installed:
```bash
# set all the environment variables
# export ZOTERO_ID=xxxx
# ...
cd zotero-arxiv-daily
uv run main.py
```
> [!IMPORTANT]
> The workflow will download and run an LLM (Qwen2.5-3B, the file size of which is about 3G). Make sure your network and hardware can handle it.

> [!WARNING]
> Other package managers like pip or conda are not tested. You can still use them to install this workflow because there is a `pyproject.toml`, while potential problems exist.

## 🚀 Sync with the latest version
This project is in active development. You can subscribe this repo via `Watch` so that you can be notified once we publish new release.

![Watch](./assets/subscribe_release.png)


## 📖 How it works
*Zotero-arXiv-Daily* firstly retrieves all the papers in your Zotero library and all the papers released in the previous day, via corresponding API. Then it calculates the embedding of each paper's abstract via an embedding model. The score of a paper is its weighted average similarity over all your Zotero papers (newer paper added to the library has higher weight).

The TLDR of each paper is generated by a lightweight LLM (Qwen2.5-3b-instruct-q4_k_m), given its title, abstract, introduction, and conclusion (if any). The introduction and conclusion are extracted from the source latex file of the paper.

## 📌 Limitations
- The recommendation algorithm is very simple, it may not accurately reflect your interest. Welcome better ideas for improving the algorithm!
- This workflow deploys an LLM on the cpu of Github Action runner, and it takes about 70s to generate a TLDR for one paper. High `MAX_PAPER_NUM` can lead the execution time exceed the limitation of Github Action runner (6h per execution for public repo, and 2000 mins per month for private repo). Commonly, the quota given to public repo is definitely enough for individual use. If you have special requirements, you can deploy the workflow in your own server, or use a self-hosted Github Action runner, or pay for the exceeded execution time.

## 👯‍♂️ Contribution
Any issue and PR are welcomed! But remember that **each PR should merge to the `dev` branch**.

## 📃 License
Distributed under the AGPLv3 License. See `LICENSE` for detail.

## ❤️ Acknowledgement
- [pyzotero](https://github.com/urschrei/pyzotero)
- [arxiv](https://github.com/lukasschwab/arxiv.py)
- [sentence_transformers](https://github.com/UKPLab/sentence-transformers)
- [llama-cpp-python](https://github.com/abetlen/llama-cpp-python)

## ☕ Buy Me A Coffee
If you find this project helpful, welcome to sponsor me via WeChat or via [ko-fi](https://ko-fi.com/tidedra).
![wechat_qr](assets/wechat_sponsor.JPG)


## 🌟 Star History

[![Star History Chart](https://api.star-history.com/svg?repos=TideDra/zotero-arxiv-daily&type=Date)](https://star-history.com/#TideDra/zotero-arxiv-daily&Date)


## V3 daily freshness and repeat recommendations

V3 aligns journal intake to the same **daily clock as arXiv** instead of using
an overlapping 3-day Crossref pool. The logical literature day remains
**20:00 ET → 20:00 ET**, but the Crossref `created-date` retrieval window is
widened by two hours on each side: **18:00 ET → 22:00 ET**. Consecutive runs
therefore overlap for only four hours around the arXiv boundary.

The overlap is retrieval-only. Every Crossref DOI/normalized-title identity that
has been successfully processed is persisted in
`SITE_OUTPUT_DIR/data/crossref-ingestion-history.json`. Records already present
in that ingestion ledger are removed **before ranking**, so the four-hour safety
margin does not make journal papers accumulate or overwhelm the arXiv pool.
Existing daily archives bootstrap the ledger conservatively on the first run.
The separate `recommendation-history.json` still controls the 7-day delivered
recommendation cooldown; ingestion history and recommendation history serve
different purposes.

The primary preparation job is scheduled at 20:17 UTC (04:17 Asia/Taipei). Normally this remains before the next 20:00 Eastern arXiv announcement, so the visible arXiv feed and the completed Crossref literature day stay aligned. If all preparation triggers are delayed past that boundary, the fallback uses the then-current source feed; the live Atom endpoint cannot recover the previous announcement. The ±2 h overlap catches ordinary
boundary/visibility jitter near 20:00 ET without reverting to a multi-day journal
candidate pool. It is a practical safety margin rather than a guarantee against
arbitrarily long Crossref indexing delays. The per-journal result cap remains
`CROSSREF_ROWS_PER_JOURNAL=100`; raise it (up to 1000) if a single busy journal
exceeds that cap. Source outages are still logged and do not stop arXiv
recommendations. No fixed journal quota is imposed.

After the unchanged embedding/MMR ranking, V3 prefers candidates outside a
**7-day recommendation cooldown** (`RECOMMENDATION_COOLDOWN_DAYS=7`). A paper
recommended September 29 becomes eligible normally on October 6. Same-day reruns
also consult history. DOI case/URL prefixes, arXiv revisions and normalized titles
are matched across sources. If too few eligible candidates remain, the highest
ranked recent papers fill the remaining slots, clearly labeled **Repeat highlight**
with the previous date in both email and the archive. Previously recommended
papers outside the cooldown are labeled **Revisit**. Scores and ranking within
each tier are unchanged. `0` disables cooldown priority but keeps repeat labels;
`MAX_PAPER_NUM=-1` still selects all candidates.

Only selected papers from a successful email send are added to the atomic ledger
at `SITE_OUTPUT_DIR/data/recommendation-history.json`. Merely fetching/ranking a
paper, or failing before/during SMTP delivery, does not consume its cooldown.
Archive generation now follows successful email delivery. The ledger works even
with `PUBLISH_SITE=false`; retain/persist this data directory between local runs.
GitHub Actions commits it alongside the archive and serializes daily runs.
Existing `data/daily/*.json` files bootstrap recommendation history without schema
migration; those old selections are treated as previously recommended (they are
not independent proof of email delivery). Same-day ledger entries are merged,
even though the daily archive snapshot remains the latest run for that date.
An invalid durable ledger fails the run rather than silently resetting history.

As with any SMTP + Git commit workflow, acceptance by SMTP and persistence cannot
be one atomic transaction. A runner crash after sending or a failed Git push can
still leave delivered papers unrecorded; inspect delivery before retrying such a
run. This is not an exactly-once email guarantee.

`CROSSREF_LOOKBACK_DAYS` is no longer used by the production workflow; the
Crossref window is fixed to one completed arXiv-clock day plus a ±2 h boundary overlap.
`RECOMMENDATION_COOLDOWN_DAYS` remains configurable and defaults to 7 days.
V2 comparison code/configuration is unaffected.

Offline regression checks (no SMTP, LLM downloads, or live feeds):

```sh
python -m unittest discover -s tests -v
python -m py_compile *.py
node --check site/assets/app.js
```

### Branch layout for this fork

- `main`: production V3, including the research archive and recommendation ledger.
- `v2-backup`: preserved V2 snapshot; not a production or scheduled-run branch.
- `own_branch`: personal work, preserved unchanged.
- `upstream`: unmodified snapshot of `TideDra/zotero-arxiv-daily`'s `main`.

The daily workflow on the default branch is scheduled at 20:17 UTC, checks out `main`,
and commits archive updates back to `main`. GitHub Pages deploys that archive
after a successful daily run. Crossref follows the completed arXiv-clock day
with a ±2 h boundary overlap filtered by the ingestion ledger; the 7-day
recommendation cooldown remains configurable.

`upstream` was synced on 2026-09-30 to commit
`1752039ad2ec41a97ea8f5e65b0838e995b8c461`. It is a clean reference for reviewing
upstream changes, not an automatic merge into production. Future syncs should
move only `upstream`; review and test selected changes before applying to `main`.

Keep `v2-backup`, `own_branch`, and `upstream` non-default. Their historical or
upstream workflows are retained faithfully but should not be manually dispatched
for production. No extra email run is required for branch housekeeping.


## Daily delivery and Pages recovery (Asia/Taipei)

- GitHub schedules wake-ups at 04:17, 06:43, 07:17, and 08:21 local time (UTC+8). The first available run prepares one digest; a run reaching the 07:15–08:00 window waits until 08:00, and a delayed run after 08:00 publishes as soon as prepared. **GitHub schedules are best-effort; exact delivery is not guaranteed.** For a stronger time guarantee, configure an independent trusted scheduler to dispatch main.yml around 08:00 Taipei using a minimally scoped credential (not stored in this public repository).
- Publication uses an explicit Taipei calendar date for subject, archive and cooldown. The existing source window, ranking, recipients, and recommendation format are retained.
- The state machine in `.daily-digest/YYYY-MM-DD/` persists only archive-bound public paper information, rendered digest HTML (without recipients), and status. Preparation commits do not modify the live site. Staged payloads are removed from the working tree after finalization (public Git history remains public). Empty digests respect SEND_EMPTY.
- A durable **sending** claim is pushed before SMTP. **accepted** is pushed after SMTP accepts at least one recipient; history and the website archive are then committed together with **sent**. A backup recovers accepted digests without resending. If SMTP outcome is ambiguous (e.g. network loss after DATA), the workflow stops and does not automatically resend. An operator must verify SMTP logs/mail delivery; only then reconcile the state's phase to accepted (known delivered) or prepared (known not delivered), retaining the staged files, and dispatch the production workflow. Do not reset an ambiguous claim merely because a workflow failed.
- Legacy daily archives count as already processed during migration. Manual production dispatch obeys the same date/time/state checks and is restricted to main. The old separate Test workflow remains an explicitly invoked debug-email workflow; use offline smoke tests for no-email validation.
- Pages checks the last **actual** successful deployment's site tree, ignoring successful skipped workflows, and deploys only changed content or an unfinished deployment. Artifact metadata is polled before deployment. If deployment fails, the next digest completion or a manual Pages dispatch retries without sending email. A manual Pages dispatch can opt into forcing a deployment.

### Followed researchers

The optional public [followed_authors.json](followed_authors.json) catalog
tracks 25 researchers in optical/electrochemical imaging and ultrafast
microscopy. Edit the list to add or remove PIs (use an empty array to disable).
The workflow checks the configured daily arXiv and journal candidates and, when
Crossref is enabled, searches all Crossref journal articles in the same
metadata-deposit window by ORCID (all 25 current researchers have verified
IDs with provenance URLs), or full name for future catalog entries without an
ORCID. The optional lookup shares a 150-second budget between two passes, with
up to 3 seconds for connection and 8 seconds for the first read (12 for retry).
Transient connection/read errors and HTTP 500/502/503/504 are retried at most
once, after the first pass. Rate limits or an explicit service backoff stop
the optional lookup. Each query is capped at 100 results; incomplete coverage
is shown in the digest and does not block normal recommendations.

Matching uses exact normalized full names (with explicit aliases). Common names
require matching ORCID or the **same author's** institutional affiliation, not
the affiliation of a different coauthor. Incomplete publisher/arXiv metadata
can cause missed matches. No papers without a named PI are inferred to be from
their lab. An arXiv preprint outside the configured feed is not independently
searched, and the Crossref deposit date is not necessarily the publication date.

New matching papers are prioritized before the ordinary recommendations, within
the existing MAX_PAPER_NUM limit. Scores, duplicate/overlap suppression and
recommendation history are unchanged; already recommended papers are not
treated as new. The email includes a per-digest match and search coverage
summary. The website adds a followed-researcher badge and optional filter,
with the default newest-first view prioritizing new followed papers within each
digest day. The archive and email use the same prepared payload; the daily
schedule, SMTP claim/recovery, and publication mechanism are unchanged.
