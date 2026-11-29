"""The in-app guide (sidebar). Plain language, for researchers. No dashes."""

GUIDE_MD = """
#### How to tag

Open a result and expand **Add tags**. The panel opens on **Apply existing tags**: pick from the task vocabulary your team has already built, or search a FAST heading, and apply. Create a new tag only when nothing in the vocabulary says what you mean. When you do, type it in your own words, separated by commas, and choose one of two ways to integrate it:

**Guided: the system integrates your tags.** It looks at what you typed, tells you if it already exists under another label, and proposes where it fits: a few existing concepts, each with a suggested relation and a confidence. Tick the ones that are true, skip the rest. One tag can take several relations (*deep learning* is a kind of *machine learning* and is also related to *neural networks*). Every accept and skip is recorded; that is how the system learns what you mean.

**Ontologist: you create the relations.** Choose the tag's kind; the kind sets its type and files it under the kind's root. Then, if you want, relate it to a specific tag yourself. Use this when the proposals miss, or when you want to say something the system would not guess: *attention head* is **part of** *transformer*; *Sam Altman* is a **member of** *OpenAI*. Repeat for as many relations as the tag deserves.

Either way, every relation goes through a consistency check before it lands. If it is refused you get a reason in plain words (for example, "this would create a loop in the hierarchy"). A refusal is not an error. It is the ontology telling you something.

#### The schema

At the top of the **Vocabulary** tab is the schema: the kinds of tag this study uses and how each behaves. For every kind you set how many levels of abstraction it has (code, category, theme), which levels may be applied to data, whether a unit may carry only one tag of that kind, whether a definition is required, and the admission policy: closed (only tags defined top-down may be applied), open (anyone may create one and it is shared at once), or gated (a new tag lives in its creator's layer until enough coders agree). Save it before coding; change it when the study demands. Every change is versioned.

#### Values

Below the schema, **Values** shows each kind's predefined categories and values and lets you change them. Stance has two levels: its categories (evaluative, epistemic, anticipatory, deontic) and the values in each. Edit a cell to rename or redefine, add a row to create, delete a row to retire, change a value's category to move it. Renaming keeps identity, so everything coded with the old label still counts; retiring removes a value from the pickers without touching what was coded with it. Every save is a new schema version.

#### Top-down and bottom-up

The **Vocabulary** tab is where a team writes its codebook before coding: define a tag, give it a kind and a definition, and place it under a parent. That is top-down. Tags created while tagging, in Guided or Ontologist, are bottom-up; they land in the same vocabulary, marked as such, so you can see what the data demanded that the codebook did not anticipate. The vocabulary is revisable: rename a tag and its identity, relations and assignments stay; retire a tag and its history stays; merge two tags and they become one concept with both labels; remove a relation that turned out wrong. Nothing is set in stone, and nothing is lost.

#### What the relations mean

**is a kind of**: a subclass. *Agentic AI* is a kind of *intelligent agents*. Everything true of the broader kind is inherited by the narrower one.
**is an instance of**: one specific thing belonging to a kind. *GPT-4* is an instance of *large language models*. Instances cannot have kinds beneath them.
**is part of**: a component. *Attention head* is part of *transformer*. A part is not a kind of the whole and inherits nothing from it.
**is an aspect of**: a facet of a topic. *AI ethics* is an aspect of *artificial intelligence*.
**is a member of**: a specific person or thing belonging to a group or organisation. *Sam Altman* is a member of *OpenAI*. It joins one individual to another and is never used for topics; a topic under a broader topic *is a kind of* it.
**is related to**: associated, with no claim about hierarchy. Use this when two concepts belong together but neither is a kind or part of the other.
**means the same as**: the same concept under another label (*ML* and *machine learning*). Use this only for genuine synonyms and spelling variants, never for near neighbours.

#### Types

A tag is a **class** (a kind; there can be many of them: *transformers*, *skeptical*), an **individual** (one specific thing: *GPT-4*, *OpenAI*), or an **event** (one happening: *the OpenAI board crisis*). The test: can there be *a kind of* this? If yes, class. If not, individual or event.

#### Threads

In the threads corpus, search results can be shown as **threads**: reply trees ranked by their matching units, with hits marked. Open one and the tree is the working surface. Tick a unit to open its tagging panel; tick several and apply tags to all of them, as units, as a **subtree** (the unit and everything beneath it) or as the whole **thread**; tick exactly two and code the **relation** between them: disputes, supports, elaborates, asks, restates, concedes. These relations are how a counter-claim is recorded: not as a tag on a comment, but as a dispute pointing at the claim it answers. **Find threads** in the search tab finds threads by topic (dense or BM25, aggregated per thread), time range, size, depth, number of authors and tags coded anywhere in the thread. Minimum matching units and the ranking rule set the balance between recall and precision.

#### Browsing the ontology

**Browse the ontology** in the search tab is retrieval from the top down: no query, just the structure. *By kind* lists a kind's categories and values with the number of units reachable beneath each; pick a category and you get everything filed under it. *By FAST* walks the controlled vocabulary with breadcrumbs, each heading showing how many units it collocates through the headings and your tags beneath it. Add nodes from either tab to a selection, combine them with *and* or *or*, optionally restrict to the last search, and show the result as threads or units. This is the hierarchy doing the collocating that canonical labels used to: a query at *Machine learning* reaches a unit tagged *neural nets* without anyone typing either.

#### Thread context

In the threads corpus a unit is a submission or a comment inside a reply tree, and who replied to whom is part of the meaning. The **In this thread** panel shows the unit's parent and its direct replies, with their tags, so a *counter-claim* can be read against the *claim* it answers. In **Browse by tags** you can also pull in the parents or replies of matched units.

#### Export context

The **Export context** tab assembles retrieved units into a block of text you can take to an external model or into a report. It generates nothing itself.

#### Monitoring

The **Ontology** tab shows the global user tag graph: your tags, the task categories they hang under, the FAST concepts they attach to, and every typed relation, coloured by kind and provenance, with the unclassified FAST links in grey. Watch it as you tag. Structure should appear where you put it and nowhere else.

#### Coding

The **Coding** tab is where tags become findings. Filter by tagger, kind or thread; count tags by user, community, thread, kind or unit type; see which tags occur together within a unit, a thread or an author; and collocate: every unit (or thread) carrying any of one set of tags together with any of another. In the threads corpus you can also ask for reply pairs: a unit tagged X whose direct reply is tagged Y, which is how a *claim* answered by a *counter-claim* is found. With "count a tag as any kind of it" on, a search for *skeptical* also finds everything you filed beneath it. Inter-coder agreement is computed per kind over units coded by two or more people: Krippendorff's alpha for one-per-unit kinds, Jaccard overlap for the rest. Every table downloads as CSV.

#### What you gain

Your tags stay in your words. The graph does the integrating: a search on *intelligent agents* reaches posts you tagged *agentic AI*; a search on a skeptical stance reaches every unit coded with any skeptical stance you later refine. The vocabulary grows with the corpus instead of being fixed in advance, and the relations you confirm teach the system to propose better ones.

#### Stance, frame and discursive role

Three different questions about the same unit. Its **stance** is the position the speaker takes toward something (after Du Bois' stance triangle), in four dimensions: **evaluative** (supportive, opposed, neutral, ambivalent), **epistemic** (accepting, skeptical, rejecting, uncertain), **anticipatory** (optimistic, pessimistic, neutral, mixed) and **deontic** (obligatory, permissible, inadvisable, prohibited). A unit takes at most one value per dimension; no stance means no tag, never "neutral". Its **frame** is the terms in which the subject is understood: what the problem is, what causes it, what should be done (after Entman); frames are yours to define. Its **discursive role** is what it does in the discourse: assertion, question, explanation, prediction, recommendation, testimony, social expression. A unit performs a role, expresses a stance and invokes a frame, independently.

**Relations between units** are coded in the thread view, from the replying unit to the one it answers: supports, contradicts (a counter-claim), challenges, elaborates, answers, restates, redirects; and three that record persuasion: **accepts** (persuaded), **concedes** (partly persuaded), **maintains** (not persuaded). If A asserts, B contradicts A, and A replies holding firm, A's reply *maintains* against B. The **outcome** of a whole branch or thread is coded once on it: persuasion, partial persuasion, consensus, dissensus or unresolved.

#### Kinds of tag

| Kind | Asks | Example | Type |
|---|---|---|---|
| **Topic** | what is this about? | agentic AI, alignment | class, anchored to FAST |
| **Actor** | who or what is implicated? | OpenAI, GPT-4, Hinton | individual |
| **Stance** | how does the speaker lean? | optimistic, skeptical | class under *Stance* |
| **Frame** | through what lens? | existential risk, labour | class under *Frame* |
| **Discursive role** | what move is this? | claim, counter-claim, anecdote | class under *Discursive role* |
| **Event** | anchored to what happening? | GPT-4 release | event under *Event* |

Topic and Actor are things in the world and connect to FAST. Stance, Frame and Discursive role are **task-relative**: they belong to the coding task, not to the world, and live under their own roots so they never get confused with topics.
"""
