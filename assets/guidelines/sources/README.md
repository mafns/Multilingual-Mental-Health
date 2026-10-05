# Guideline source documents

Put licensed or institutional source material here, then rebuild the index with
`python -m app.rag_ingest`. Files in this folder are git-ignored so copyrighted text
(for example DSM-5-TR chapters or the C-SSRS manual) is never committed to the repository.

Supported formats: `.md`, `.txt`, and `.pdf` (PDF needs `pip install pypdf`).
Subfolders are scanned too.

Each document is split along markdown headings and paragraphs into chunks of about
1,200 characters. Every chunk gets a stable `guideline_id`: the base ID for a
single-chunk document, or `<base>-S01`, `<base>-S02`, ... for longer ones. Clinical flags
cite these IDs, so keep them stable between rebuilds.

Optional front matter at the top of a `.md` or `.txt` file sets the metadata:

```
---
guideline_id: DSM5TR-MDD-FULL
title: DSM-5-TR Major Depressive Disorder (licensed full text)
source: American Psychiatric Association, DSM-5-TR (2022)
source_url: https://www.psychiatry.org/psychiatrists/practice/dsm
cluster: affect_mood
symptom_domains: affective, functional, risk
license: Institutional licence, internal use only
---
```

- `guideline_id` defaults to `SRC-<FILE-NAME>`.
- `cluster` is one of `trauma_stressor`, `affect_mood`, `behavior_coping`, `somatic`.
- `symptom_domains` lists the flag domains the document can support
  (`affective`, `somatic`, `functional`, `risk`, `resource`). Flags in the `risk` domain only
  fall back to documents that list `risk`.

Run `python -m app.rag_ingest --list` to check the IDs before rebuilding.
