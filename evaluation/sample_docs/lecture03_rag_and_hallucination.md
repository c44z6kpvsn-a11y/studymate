# Lecture 3 - Retrieval-Augmented Generation and Hallucination

## Hallucination
A hallucination is output from a language model that sounds fluent and confident but is false or not supported by any source. Hallucinations happen because the model generates the most plausible continuation of text, not a verified fact. They are more likely when the question is about niche or recent information, when the prompt is vague, or when the model is pushed to answer something it does not know.

## Retrieval-Augmented Generation (RAG)
Retrieval-Augmented Generation (RAG) reduces hallucination by giving the model relevant source text at question time. A RAG system has two phases.
Indexing phase: documents are loaded, split into chunks, converted into embeddings, and stored in a vector database.
Query phase: the user's question is embedded, the most similar chunks are retrieved, and these chunks are inserted into the prompt as context. The model is instructed to answer only from that context.

## Chunking
Chunking splits long documents into smaller passages. Chunks that are too large waste context and mix topics; chunks that are too small lose meaning. A common choice is a few hundred to about a thousand characters with an overlap of 10-20 percent, so that sentences at the boundary are not lost.

## Embeddings and vector databases
An embedding is a list of numbers (a vector) that represents the meaning of a text. Texts with similar meaning have vectors that are close together, which is usually measured with cosine similarity. A vector database, such as ChromaDB, stores embeddings and quickly finds the nearest vectors to a query vector. This is called semantic search, because it matches meaning rather than exact keywords.

## Grounding and citations
Grounding means tying every statement in the answer to the retrieved sources. Asking the model to cite source identifiers (for example [S1]) makes answers verifiable: a student can open the source and check the claim. A well-grounded system should also say "the material does not cover this" when retrieval finds nothing relevant, instead of guessing.

## Evaluating a RAG assistant
A RAG assistant is evaluated on a test set of questions with reference answers. Useful metrics are: accuracy (does the answer contain the correct facts), relevance (does it address the question), format consistency (does the output follow the required template, such as valid JSON), and hallucination rate (the share of answers that contain claims not supported by the sources). Unanswerable questions should be included in the test set to check that the system refuses to guess. Results are then used for iterative prompt refinement.

## Agents
An LLM agent is a system in which the model decides on steps and calls tools, such as a retriever, in a loop to reach a goal. Frameworks like LangChain and LangGraph help build such systems; LangGraph represents the agent as a graph of steps (nodes) with edges, which makes loops such as "check and revise" explicit.
