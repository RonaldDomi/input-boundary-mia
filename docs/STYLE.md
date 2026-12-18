# Style rules for decks and reports

Ronald's rules for everything visual in this repo: the talk (`docs/presentation.html`), the story decks, and the HTML reports. They were collected from his reviews (Nov–Dec 2026) and replace an agent's defaults. Edit this file, not a memory note, when a rule changes.

## The one rule

**Visuals are king.** A slide or report page is a picture with a few words, not a paragraph with a picture. Ronald narrates; the page shows. If a slide needs a paragraph to be understood, split it: keep the picture, move the explanation to a supporting slide.

## Layout

- No subtitle under a title, except the paper reference when the whole slide is about one paper ("Duan et al. 2024").
- Titles fit one line at 40 px (about 50 characters).
- **Bottom text is off by default.** No closing line, no rule, no "takeaway", no legend-in-prose. A visual that needs a sentence gets one short caption, centred under that visual, and only when the picture cannot carry it. Prefer labels inside the picture to a sentence below it.
- Comparison slides: two columns, **text left, time series right**, headings just "text" and "time series". Keep the columns even when one side has little content.
- Everything inside a pane is centred on the pane's axis (x = 330 left, 930 right): chart labels, legends, captions, quotes.
- Mechanism first, then the models that use it. Cards: name plus one line on the left, model chips right-aligned in up to two rows.
- **Vertical spacing, in numbers:** title at y 68; with an under-title (y 112) the column headings go at y ≥ 190, else 150; content starts ≥ 35 px below a heading rule; ≥ 40 px between blocks in a column; nothing sits closer than 30 px to the element above it. Check every screenshot for this before showing it.
- Chapter dividers between parts of a deck: one centred sentence, no number, plain wording ("Time series", not "Now, time series").
- Diagram arrows go straight down or straight across. A fork is one vertical arrow splitting into two equal branches; no diagonals, no pipelines of boxes with different widths.

## Colour

- **Red and blue mean member and non-member**, nothing else.
- All text black. Grey only for borders, backgrounds and bar fills; fills dark enough to read (`#5f666e`). Token boxes: grey fill, grey border, black text.
- Green only for "the true value" (an old convention in the talk).
- **Grey background = not approved yet.** Every new slide starts on a light grey background (`#f3f3f1`, full-slide rect before the title; panels stay white). It turns white only when Ronald says the slide is good. A slide whose content is still being worked out keeps the grey.
- A worked example on a method slide gets one accent colour used for nothing else on that slide (`#1a6fb5`); the explanation stays black.

## Content

- **Every borrowed figure or number names its paper and year on the slide** ("Duan et al. 2024, Table 1"). Our own figures say "our run, model, dataset". Never "their Table 2", never a bare benchmark name.
- **A paper's own figure or table beats a redrawing.** One representation per fact: when the crop is on the slide, do not also draw bars of the same numbers. A drawing is the fallback when the paper has no figure.
- **Explain the exam before the result.** When a benchmark appears (MIMIR, CheckMIABench, OLMo-Detect), a slide says what it is, which models it ran on, what those models were trained on, and how the split was made, before any table of its numbers.
- Say the thing directly ("BPE, vocabulary 32k–50k"), not a paraphrase ("one kind of token"). Define a term once, in one line, when it first appears. No citation symbols or shorthand on slides: "section 3" not "§3"; spell out FPR the first time.
- **Worked examples:** a method slide runs one shared example through every step (one sentence at the top, each recipe's reading of it below, in the accent colour). Methodology, not hyperparameters: "fit a classifier on word counts", not "80/20 split, 10-fold".
- Made-up numbers are labelled "made-up example"; real numbers are the paper's.
- Transformations are drawn as arrows into numbers (text → token ids; values → bin ids), not text into text. Make the order of steps explicit where two things could be confused (normalisation before the tokeniser in TS; none in text).
- Only mention things we actually did or use. No "learned separator"; we never trained one.
- When Ronald asks "what is the point of this graphic", the answer becomes the caption under it, or the graphic goes.
- **Say it, don't ask it.** Slide text states what is done or what is true, in the simplest words: "the loss attack, calibrated against how easy the text is", not "is the loss low once we allow for how easy the text is?". No question titles, no rhetorical questions, no "why would…". A list is ordered by something the reader can see (year, step, size), and a column heading names the thing in the column ("how the attack works"). One idea per line; a second idea gets a second line.
- **No redundant text.** If the visual already shows it (a dashed line at 0.5 already says what a coin flip is), no text repeats it. No questions as slide text: a slide gives information, Ronald asks the questions.

## Working with Ronald on a deck

- When he says "I don't understand X", explain in chat first; change the slide only when he asks. The slide then gets the explanation he understood.
- Only the slide he names changes. If the content he describes is on another slide, say so in one line and do that one.
- "Nuke it" means delete section and code, then re-read the slide map. Code blocks are not in slide order in the file; remove by marker, never by assumed position.
- Render every changed slide (headless Chrome, 1280×720) and look at it before showing him.
- **Never commit `docs/presentation.html` on your own.** Ronald says when a commit comes; the agent only edits and renders.

## Explaining results in chat

The opposite of the pages: slowly, simple words, every term defined the first time, the experiment recapped before the number, each number with what it measures and what chance would be, a short interpretation. He will ask for more.

## Knowledge base

- **No sticker on a paper Ronald has not read** (2026-12-18). The proposed sticker waits in an HTML comment on the card; it becomes visible when he has gone over the paper and agreed the wording.
- The sidebar notes list stays collapsed by default.
