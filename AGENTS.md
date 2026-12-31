# Independent Sales Five Hybrid MCP

- This is a separate service. Never change the existing sales5-knowledge service, its configuration, running processes, source database, product cards, or client registration.
- Original documents are read-only and are not needed by this service.
- All snapshots, vectors, model downloads and reports belong in ignored `data/`.
- Preserve source IDs, relative paths, locators, SHA256, units, conditions, OCR status and unknown values. Similarity is not proof of applicability.
- Serve immutable snapshots; build indices offline. No document parsing, ingestion or model downloads in tool handlers.
- Test changed components and the real MCP stdio client. Test HTTP authentication and source read boundaries.
