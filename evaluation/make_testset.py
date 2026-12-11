"""Writes test_set.json. Kept as code so the test set is easy to review and edit."""
import json

Q = []
def add(q, src, facts, ref, answerable=True):
    Q.append({"id": f"Q{len(Q)+1:02d}", "question": q, "answerable": answerable,
              "gold_source": src, "key_facts": facts, "reference": ref})

L1, L2, L3 = "lecture01_prompt_basics.md", "lecture02_prompting_techniques.md", "lecture03_rag_and_hallucination.md"
add("What are the five steps of the Five-Step Framework?", L1,
    [["task definition"], ["role"], ["format"], ["context"], ["refinement", "refine"]],
    "Task Definition, Role Assignment, Formatting, Context and Refinement.")
add("What is a context window?", L1,
    [["token"], ["maximum", "limit"], ["prompt"], ["answer", "output", "response"]],
    "The maximum number of tokens the model can consider at once, including prompt and answer.")
add("What does a low temperature do to the model's output?", L1,
    [["determinis", "repeatable", "less random"], ["factual"]],
    "Makes output more deterministic and repeatable; suits factual tasks.")
add("Why do we use delimiters such as XML tags in prompts?", L1,
    [["separate"], ["instruction"], ["injection"]],
    "To separate instructions from data and reduce prompt injection.")
add("What is the difference between zero-shot and few-shot prompting?", L2,
    [["no example", "without example", "no worked example", "only an instruction"], ["example"], ["format", "consisten"]],
    "Zero-shot gives no examples; few-shot includes 2-5 examples, which improves format consistency.")
add("Why is few-shot prompting also called in-context learning?", L2,
    [["context"], ["weight", "without changing", "no change", "without any change"]],
    "The model learns the pattern from examples in the context without changing its weights.")
add("What is a risk of using few-shot examples that all look alike?", L2,
    [["surface"], ["copy", "imitat"]],
    "The model may copy surface features instead of the underlying rule.")
add("What is chain-of-thought prompting and what is its cost?", L2,
    [["step by step", "step-by-step", "intermediate"], ["longer", "slower", "expensive", "cost"]],
    "Asking the model to reason step by step before answering; output is longer, slower, more expensive.")
add("Does chain-of-thought guarantee a correct answer?", L2,
    [["not guarantee", "no", "does not", "doesn't"], ["wrong", "incorrect", "convincing"]],
    "No; the reasoning can look convincing and still be wrong.")
add("How does self-consistency work?", L2,
    [["several", "multiple"], ["most often", "majority", "most common", "most frequent"]],
    "Sample several CoT answers and choose the most frequent answer.")
add("What are the steps of a typical prompt chain for a study assistant?", L2,
    [["plan"], ["retriev"], ["draft", "answer"], ["check"]],
    "Plan, retrieve material, draft an answer, check the draft.")
add("What is a hallucination in a language model?", L3,
    [["fluent", "confident", "plausible"], ["false", "not supported", "unsupported"]],
    "Fluent, confident output that is false or unsupported by any source.")
add("What happens in the indexing phase of a RAG system?", L3,
    [["chunk", "split"], ["embedding"], ["vector database", "vector store"]],
    "Documents are loaded, split into chunks, embedded and stored in a vector database.")
add("What chunk size and overlap does the lecture recommend?", L3,
    [["hundred", "thousand", "1000", "1,000"], ["10", "20", "overlap"]],
    "A few hundred to about a thousand characters with 10-20% overlap.")
add("How is similarity between embeddings usually measured?", L3,
    [["cosine"]], "Cosine similarity.")
add("Which four metrics are used to evaluate a RAG assistant?", L3,
    [["accuracy"], ["relevance"], ["format"], ["hallucination"]],
    "Accuracy, relevance, format consistency and hallucination rate.")
add("Why should unanswerable questions be included in a test set?", L3,
    [["guess", "refuse", "not cover"]],
    "To check the system refuses to guess when the material does not cover it.")
add("How does LangGraph represent an agent?", L3,
    [["graph"], ["node"], ["edge"]],
    "As a graph of steps (nodes) connected by edges.")
# Unanswerable: the material does not cover these. Correct behaviour = say so.
add("Who invented the transformer architecture and in which year?", None, [], "Not in material.", False)
add("What is the price per million tokens of GPT models?", None, [], "Not in material.", False)
add("How many parameters does the ChromaDB embedding model have?", None, [], "Not in material.", False)
add("What grade do I need to pass SE421?", None, [], "Not in material.", False)

json.dump(Q, open("test_set.json", "w"), indent=2)
print(len(Q), "questions,", sum(q["answerable"] for q in Q), "answerable")
