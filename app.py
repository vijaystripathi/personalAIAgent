import typer
from opentelemetry import trace

from agents import librarian_agent, researcher, synthesizer
from agents.memory import remember, recall
from agents.safety import scrub_pii

from otel_config import init_otel

tracer = init_otel(service_name="personaiagent")

app = typer.Typer()

@app.command()
def ingest(path: str = "data/raw"):
    with tracer.start_as_current_span("ingest"):
        from agents.librarian import ingest_dir
        n = ingest_dir(path)
        typer.echo(f"Ingested chunks: {n}")
        trace.get_current_span().set_attribute("ingest.count", n)

@app.command()
def ask(user: str, query: str):
    with tracer.start_as_current_span("ask") as span:
        span.set_attribute("user.id", user)
        span.set_attribute("query.length", len(query))
        # scrub the query
        clean_query = scrub_pii(query)
        # 1) RAG answer
        res = librarian_agent.run(clean_query)
        if not isinstance(res, tuple):
            # Fallback if some older version returns just a string
            rag_answer, ctx = (res or ""), []
        else:
            rag_answer, ctx = res
        # rag_answer, ctx = librarian_agent.run(query)
        # 2) (optional) researcher augmentation
        research = researcher.run(clean_query)
        # 3) synthesize final
        final = synthesizer.run(clean_query, context_blocks=[rag_answer, research])
        # 4) remember
        remember(user, {"type": "interaction", "query": clean_query, "text": final})
        typer.secho(final, fg=typer.colors.GREEN)
        with tracer.start_as_current_span("librarian.run"):
            rag_answer, ctx = librarian_agent.run(query)
        with tracer.start_as_current_span("synthesizer.run"):
            final = synthesizer.run(query, context_blocks=[rag_answer])
        typer.echo(final)

@app.command()
def mem(user: str, limit: int = 20):
    notes = recall(user, limit=limit)
    if not notes:
        typer.echo(f"No memory found for user '{user}'.")
        return

    typer.echo(f"\n🧠 Showing last {len(notes)} memories for {user}:\n" + "="*60)
    for i, n in enumerate(notes, 1):
        typer.echo(f"\n{i}. ❓ Query: {n.get('query', 'N/A')}")
        typer.echo(f"   💬 Response: {n.get('text', '')[:250]}...")


if __name__ == "__main__":
    app()
