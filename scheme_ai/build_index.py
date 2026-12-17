"""Build lightweight model/index during deployment, never on a live user request."""
from .catalog import load_catalog
from .vector_store import build_index, open_index
from .retrieve import retrieve_records

def main():
    records=load_catalog()
    print("Public catalog:",sum(r.kind=="scheme" for r in records),"schemes,",sum(r.kind=="vacancy" for r in records),"recruitment listings.",flush=True)
    metadata=build_index(records)
    # Real inference smoke test. The same quantized model indexes and searches.
    store=open_index(records)
    matches=retrieve_records("computer science recruitment",records,store,"vacancy")
    if not matches:
        raise RuntimeError("Expected non-empty vacancy results after building the index.")
    print("Index ready:",metadata["record_count"],"records,",metadata["chunk_count"],"chunks.",flush=True)
    print("Vector dimension:",metadata["dimension"],flush=True)
    print("Sample local search (no Gemini request):",flush=True)
    for r in matches:print(f"[{r.id}] {r.title}")
if __name__=="__main__":main()
