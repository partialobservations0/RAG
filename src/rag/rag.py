import logging 
import os
from pathlib import Path

import ollama
import chromadb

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

def example_embed(input=INPUT):

    for i, d in enumerate(input):
        response = ollama.embed(
            model = "mxbai-embed-large",
            input = d
        )
        embeddings = response['embeddings']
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

def main():
    example_embed(INPUT)
    data = retrieve()
    logger.info(data)


if __name__ == '__main__':
    load_docs()
    #main()
