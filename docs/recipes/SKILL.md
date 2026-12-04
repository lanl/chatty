---
name: chatty-recipes
description: Guides for common jobs done with Chatty, text-fetch and LitKit, such as finding every model or measurement of something in the literature. Use when a user describes a goal rather than a command. Each recipe says what to ask the user, which route usually works, and what to deliver.
---

# Chatty recipes

A recipe is a guide for one kind of job, not a script. Read the matching recipe, ask the user what it lists, then adapt the route to their goal. For command details, use the `chatty-corpus` skill (`chatty skill`).

| Recipe | Use when the user wants to… |
|---|---|
| [build-corpus](build-corpus.md) | build a topic corpus on demand. Other recipes use it when no suitable corpus exists |
| [census](census.md) | find every instance of something in the literature (every model of a system, every reported value of a quantity) and tabulate it |
| [reference-check](reference-check.md) | check a manuscript's references before submission: they exist, their details are correct, and they support the sentences that cite them |
| [for-and-against](for-and-against.md) | weigh a claim: gather the evidence for it and against it, as the literature stands |

If no recipe matches, work from the `chatty-corpus` skill directly.
