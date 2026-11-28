
def build_context(results, document_names=None):
    """
    Format retrieved passages with document names and page numbers.
    """

    if not results:
        return ""

    document_names = document_names or {}
    context_parts = []

    for index, result in enumerate(results, start=1):
        document_id = result.get("document_id", "unknown")
        document_name = document_names.get(
            document_id,
            document_id
        )

        page = result.get("page", "unknown")
        text = result.get("text", "")

        context_parts.append(
            f"[Source {index}: {document_name}, Page {page}]\n{text}"
        )

    return "\n\n".join(context_parts)
