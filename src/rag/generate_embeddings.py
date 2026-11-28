import logging
import ollama 

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger('emb')
logger.setLevel('INFO')

def main():
    logger.info('hi')
    batch = ollama.embed(
        model = 'embeddinggemma',
        input = [
            'The quick brown fox jumps over the fence',
            'The old man and the sea',
            'Quantum mechanics is tough to crack'
        ]
    )
    print(len(batch['embeddings']))  # number of vectors
    emb1 = batch['embeddings'][0]
    logger.info(emb1)

if __name__ == '__main__':
    main()