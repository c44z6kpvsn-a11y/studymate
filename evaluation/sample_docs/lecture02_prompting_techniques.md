# Lecture 2 - Prompting Techniques

## Zero-shot prompting
In zero-shot prompting the model receives only an instruction and the input, with no worked examples. It relies entirely on what the model learned during training. Zero-shot prompts are short and cheap, and they work well for common tasks, but the output format and style can vary from run to run.

## Few-shot prompting
In few-shot prompting the prompt includes a small number of input-output examples (usually two to five) before the real input. The examples show the model the expected format, tone and level of detail. This is also called in-context learning, because the model learns the pattern from the context without any change to its weights. Few-shot prompting usually improves format consistency. Examples should be diverse and representative; if all examples look alike, the model may copy surface features instead of the underlying rule.

## Chain-of-thought prompting
Chain-of-thought (CoT) prompting asks the model to reason step by step before giving the final answer, for example by adding "Let's think step by step" or by asking for a reasoning field before the answer field. Writing out intermediate steps helps on multi-step problems such as arithmetic, logic and questions that combine several facts. The cost is longer, slower and more expensive output. CoT does not guarantee correctness: the reasoning can look convincing and still be wrong.

## Self-consistency
Self-consistency samples several chain-of-thought answers to the same question and picks the answer that appears most often. It is more reliable than a single chain but multiplies the cost.

## Prompt chaining
Prompt chaining splits a complex task into a sequence of smaller prompts, where the output of one step becomes the input of the next. A typical chain for a study assistant is: plan the task, retrieve relevant material, draft an answer, then check the draft. Chaining makes each step simpler, easier to test and easier to debug, and lets you use different settings for different steps.

## Self-critique and verification
In a self-critique step the model reviews its own draft against a checklist or the source material and then revises it. A verification step can catch unsupported claims, missing citations and format errors before the answer reaches the user.

## Role prompting
Role prompting assigns a persona, such as "You are an exam coach". Roles change style and focus; for example, an exam coach writes practice questions and explanations, while a tutor explains concepts patiently.
