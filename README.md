# GraphQA Lab

An interactive knowledge-graph question answering workspace. Manage subject–predicate–object triples, inspect the graph as nodes and directed labeled edges, select graph elements to inspect connected facts, and export JSON, CSV, or Turtle.

## Run locally

```bash
npm install
npm run dev
```

## Build

```bash
npm run build
```

The graph and triple table share one in-memory dataset. Add, edit, or delete a triple and the visualization updates immediately.