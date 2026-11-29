import logging
import os

import chromadb
import ollama

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger('src-rag')
logger.setLevel('INFO')
logger.info('HI')

COLLECTION = chromadb.Client().create_collection(name='docs')

INPUT = [
    'The quick brown fox jumps over the fence',
    'The old man and the sea',
    'Quantum mechanics is tough to crack'
    ]

#CWD = Path.cwd()
CWD = os.getcwd()
logger.info(CWD)
PATH_TO_DOCS = os.path.join(CWD, 'docs/')
logger.info(PATH_TO_DOCS)
ALLOWED = {"public":["public"], "hr":["public", "hr"]}


def read_file(file):
    with open(file, 'r') as f:
        lines = f.readlines()
        role_line = lines[0]
        role = role_line.split(':')[1].strip()
        text = "".join(lines[1:])
        return{'role': role, 'text': text, 'source': os.path.basename(file)}

def load_docs():
    docs = []
    for file in os.listdir(PATH_TO_DOCS):
        docs.append(read_file(PATH_TO_DOCS + file))
    return docs

def get_chunks(text, chunk_size=500, overlap=100):

    if chunk_size <= overlap:
        raise ValueError(" chunk size must be greater than overlap ")
    len_text = len(text)
    chunked_text = []
    for i in range(0, len_text, chunk_size - overlap):
        if i + chunk_size < len_text:
            chunked_text.append(text[i:i+chunk_size])
        else:
            chunked_text.append(text[i:])
            break
    return chunked_text


def example_embed(input=INPUT):

    for i, d in enumerate(input):
        response = ollama.embed(
            model = "mxbai-embed-large",
            input = d
        )
        embeddings = response["embeddings"]
        COLLECTION.add(
            ids = str(i),
            embeddings = embeddings,
            documents = [d]
        )
    
def retrieve(query = "What animals are llamas related to"):
    response = ollama.embed(
        model = 'mxbai-embed-large',
        input = query
    )
    embeddings = response['embeddings']
    results = COLLECTION.query(
        query_embeddings = embeddings,
        n_results = 1
    )
    data = results['documents'][0][0]
    return data

def build_index(docs):

    collection_policies = chromadb.Client().get_or_create_collection("policies_doc")
    for doc in docs:
        source,role = doc["source"],doc["role"] 
        id = 0
        for id, chunk in enumerate(get_chunks(doc["text"])):
            response = ollama.embed("mxbai-embed-large", input=chunk)
            embeddings = response["embeddings"]
            ids = f"{source}-{id}"
            collection_policies.add(ids = ids, embeddings=embeddings, documents=chunk, metadatas={
                                                                                        'source':source,
                                                                                        'role':role
                                                                                        })
    return collection_policies

def search(collection, question, role, k=3):
    response = ollama.embed(model='mxbai-embed-large', input=question)
    q_vec = response["embeddings"]
    results = collection.query(query_embeddings=q_vec,
                               n_results=k,
                               where={"role": {"$in": ALLOWED[role]}}
    )
    texts = results["documents"][0]
    metas = results["metadatas"][0]
    return [(text, meta["source"]) for text, meta in zip(texts, metas)]



def main():
    example_embed(INPUT)
    data = retrieve()
    logger.info(data)


if __name__ == '__main__':
    docs = load_docs()
    c = build_index(docs)
    #main()
    q = "What is the salary band for a senior engineer?"
    print("public:", [src for _, src in search(c, q, "public")])
    print("hr:    ", [src for _, src in search(c, q, "hr")])