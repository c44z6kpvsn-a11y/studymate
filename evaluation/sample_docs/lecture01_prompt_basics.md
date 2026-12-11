# Lecture 1 - Foundations of Prompt Engineering

## What is prompt engineering?
Prompt engineering is the practice of designing and refining the input text (the prompt) given to a large language model (LLM) so that the model produces useful, accurate and well-formatted output. Because an LLM predicts the next token based on everything in its context window, small changes in wording, order or examples can change the result a lot. Prompt engineering is therefore an iterative design activity, similar to debugging code.

## Tokens and the context window
LLMs do not read words; they read tokens. A token is a piece of text, often a word fragment of about four characters in English. The context window is the maximum number of tokens the model can consider at once, including both the prompt and the model's answer. Anything outside the context window is invisible to the model. Long documents must therefore be shortened, split, or retrieved selectively.

## The Five-Step Framework
In this course we design every prompt with the Five-Step Framework:
1. Task Definition - state exactly what the model must do, using an action verb (summarize, classify, answer, generate).
2. Role Assignment - give the model a persona such as "experienced tutor" or "strict reviewer". A role sets tone, vocabulary and the level of detail.
3. Formatting - specify the shape of the output, for example a bullet list, a table or a JSON object with named fields. A clear format makes the output easy to parse by a program.
4. Context - supply the background information the model needs: the audience, source documents, constraints, and definitions.
5. Refinement - test the prompt, look at failures, and add rules or examples that fix them. Refinement is repeated until the output is reliable.

## Clear instructions
Good prompts are specific. Instead of "Tell me about databases", write "Explain in three sentences, for a first-year student, the difference between a relational and a document database." Specific prompts reduce ambiguity, and ambiguity is a common cause of off-topic or overly generic answers.

## Temperature
Temperature is a sampling setting that controls randomness. A low temperature (close to 0) makes the output more deterministic and repeatable, which suits factual tasks. A high temperature makes the output more varied and creative, which suits brainstorming. Some newer models fix sampling settings and expose other controls instead.

## Delimiters
Delimiters such as XML-style tags (<document> ... </document>), triple quotes or headings separate instructions from data. They help the model understand which part of the prompt is the text to work on, and they reduce prompt injection, where text inside the data tries to act like an instruction.
