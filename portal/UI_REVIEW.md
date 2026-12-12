# Workbook companion UI review · 12 December 2026

The release passed the requested 9.9/10 expert review. An independent reviewer
scored the integrated site. Two contributors also reviewed surfaces outside
their implementation assignments.

| Area | Score | What the reviewer checked |
| --- | ---: | --- |
| Finding and completing tasks | 3.0/3 | Start a first session, resume Week 9, search, choose a week and switch lesson materials using the keyboard. |
| Reading and mathematics | 2.5/2.5 | Reach the explanation, pan a wide equation, read the overflow cue, and return focus after enlarging a notebook figure. |
| Mobile usability | 2.0/2 | Check eight routes at five widths from 320 to 1440 pixels. All 40 combinations fit without page-level horizontal overflow. Check zero and full progress counts on phones. |
| Visual harmony and favicon | 1.4/1.5 | Inspect the workbook mark at 16 and 32 pixels on light and dark tab surfaces. The revision queue's adjacent status cards still make it denser than the reader. |
| Local Jupyter handoff | 1.0/1 | Choose a week, download its ZIP, inspect the notebook and helpers, switch platform instructions and distinguish hosted examples from local Python. |

In the Week 9 lecture, the article began about 405 pixels from the top of a
390-pixel-wide phone. At desktop width it began about 415 pixels from the top.
The tab icon, sidebar mark, legacy multi-size icon and touch icon use one
SVG drawing. The mark's bookmark detail is clearest at 32 pixels and above.

The independent review completed 15 task groups in Chromium. Firefox and
WebKit spot checks covered home, lecture, downloads and experiments at 390px,
including keyboard panning of a wide equation. The score describes the
reviewers’ assessment of these workflows. Learner comprehension and
assistive-technology use by human participants were outside this review.
