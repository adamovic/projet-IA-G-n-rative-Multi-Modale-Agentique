"""Lecteur PDF LlamaIndex : texte, tableaux et images avec leur numéro de page."""

import re
from pathlib import Path
from typing import List

import pymupdf
from llama_index.core.readers.base import BaseReader
from llama_index.core.schema import Document

CAPTION = re.compile(r"^(Figure|Fig\.|Table|Tableau)\s*\d+\s*[:.\-–]", re.IGNORECASE)
MIN_IMAGE_PIXELS = 64


def _captions(page: pymupdf.Page) -> list[tuple[pymupdf.Rect, str]]:
    return [
        (pymupdf.Rect(block[:4]), " ".join(block[4].split()))
        for block in page.get_text("blocks")
        if CAPTION.match(block[4].strip())
    ]


def _nearest_caption(rect: pymupdf.Rect, captions: list, prefix: str) -> str:
    """Légende la plus proche verticalement (sous une figure, au-dessus d'un tableau)."""
    matching = [
        (min(abs(box.y0 - rect.y1), abs(rect.y0 - box.y1)), text)
        for box, text in captions
        if text.lower().startswith(prefix)
    ]
    return min(matching)[1] if matching else ""


def _table_markdown(page: pymupdf.Page, bbox: pymupdf.Rect) -> str:
    """Reconstruit lignes et colonnes d'un tableau à partir de la position des mots.

    Les tableaux scientifiques ont peu de filets : find_tables() trouve leur cadre mais fusionne
    les lignes. Un exposant est noté ^ (10^20).
    """
    spans = []
    for block in page.get_text("dict", clip=bbox)["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                if span["text"].strip():
                    spans.append(span)
    if not spans:
        return ""

    rows: list[list[dict]] = []
    body_size = max(span["size"] for span in spans)
    for span in sorted(spans, key=lambda item: item["origin"][1]):
        if rows and abs(span["origin"][1] - rows[-1][0]["origin"][1]) <= body_size * 0.45:
            rows[-1].append(span)
        else:
            rows.append([span])

    cells_by_row = []
    for row in rows:
        row.sort(key=lambda item: item["bbox"][0])
        baseline = max(row, key=lambda item: item["size"])["origin"][1]
        cells: list[list] = []
        for span in row:
            x0, _, x1, _ = span["bbox"]
            raised = span["size"] < body_size * 0.85 and span["origin"][1] < baseline - 1
            text = ("^" if raised else "") + span["text"].strip()
            if cells and x0 - cells[-1][1] < body_size * 0.6:
                glue = "" if raised or x0 - cells[-1][1] < 1 else " "
                cells[-1][1:] = [max(x1, cells[-1][1]), cells[-1][2] + glue + text]
            else:
                cells.append([x0, x1, text])
        cells_by_row.append(cells)

    # Une séparation de colonnes est une bande verticale traversée par une cellule au plus
    # (un titre ou une remarque peut couvrir plusieurs colonnes).
    left = int(min(cell[0] for cells in cells_by_row for cell in cells))
    right = int(max(cell[1] for cells in cells_by_row for cell in cells)) + 1
    allowed = 1 if len(cells_by_row) > 3 else 0
    columns: list[list[int]] = []
    for x in range(left, right + 1):
        filled = sum(any(c[0] <= x + 0.5 <= c[1] for c in cells) for cells in cells_by_row)
        if filled > allowed:
            if columns and columns[-1][1] == x - 1:
                columns[-1][1] = x
            else:
                columns.append([x, x])
    if len(columns) < 2 or len(cells_by_row) < 2:
        return ""

    lines = []
    for cells in cells_by_row:
        values = [""] * len(columns)
        for x0, x1, text in cells:
            center = (x0 + x1) / 2
            index = min(
                range(len(columns)),
                key=lambda i: max(columns[i][0] - center, center - columns[i][1], 0),
            )
            values[index] = f"{values[index]} {text}".strip()
        lines.append("| " + " | ".join(value.replace("|", "/") for value in values) + " |")
    lines.insert(1, "|" + "---|" * len(columns))
    return "\n".join(lines)


def _split_caption(caption: str, position: int, count: int) -> str:
    """« Figure 2: (left) A. (right) B. » décrit deux images : garde la partie de chacune."""
    parts = re.match(r"(.+?)\s*[:.]\s*\(left\)\s*(.+?)\s*\(right\)\s*(.+)", caption, re.IGNORECASE)
    if not parts or count != 2:
        return caption
    side = ("left", "right")[position]
    return f"{parts[1]} ({side}): {parts[2 + position]}"


class MaintiDocPDFReader(BaseReader):
    """Produit des Documents LlamaIndex de type text, table et image."""

    def load_data(self, pdf_path: Path, image_dir: Path) -> List[Document]:
        image_dir.mkdir(parents=True, exist_ok=True)
        documents: List[Document] = []
        with pymupdf.open(pdf_path) as pdf:
            if not pdf.is_pdf or pdf.needs_pass:
                raise ValueError("Sélectionnez un PDF sans mot de passe.")
            if len(pdf) > 300:
                raise ValueError("Le PDF doit contenir au maximum 300 pages.")
            seen_images: set[int] = set()
            for page in pdf:
                number = page.number + 1
                captions = _captions(page)
                table_boxes = self._tables(page, number, captions, documents)
                self._images(page, number, captions, image_dir, seen_images, documents)

                blocks = [
                    block[4].strip()
                    for block in page.get_text("blocks")
                    if block[6] == 0
                    and not any(
                        pymupdf.Rect(block[:4]).intersects(box)
                        and (pymupdf.Rect(block[:4]) & box).get_area()
                        > 0.5 * pymupdf.Rect(block[:4]).get_area()
                        for box in table_boxes
                    )
                ]
                text = "\n\n".join(block for block in blocks if block)
                # Mots coupés en fin de ligne, puis retours à la ligne internes aux paragraphes.
                text = re.sub(r"(?<=[a-zà-ÿ])-\n(?=[a-zà-ÿ])", "", text)
                text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
                if text:
                    documents.append(Document(text=text, metadata={"kind": "text", "page": number}))
        if not any(document.metadata["kind"] == "text" for document in documents):
            raise ValueError("Ce PDF ne contient pas de texte extractible.")
        return documents

    def _tables(self, page, number, captions, documents) -> list[pymupdf.Rect]:
        boxes = []
        for table in page.find_tables().tables:
            box = pymupdf.Rect(table.bbox)
            markdown = _table_markdown(page, box)
            if not markdown:
                continue
            boxes.append(box)
            caption = _nearest_caption(box, captions, "tab")
            documents.append(
                Document(
                    text=f"{caption}\n\n{markdown}".strip(),
                    metadata={"kind": "table", "page": number, "caption": caption},
                )
            )
        return boxes

    def _images(self, page, number, captions, image_dir, seen, documents) -> None:
        regions = []
        for image in page.get_images(full=True):
            xref, width, height = image[0], image[2], image[3]
            if xref in seen or min(width, height) < MIN_IMAGE_PIXELS:
                continue
            seen.add(xref)
            regions.extend(page.get_image_rects(xref)[:1])
        # Figure vectorielle : une légende « Figure N » sans image intégrée au-dessus d'elle.
        for caption_box, text in captions:
            if not text.lower().startswith("fig") or any(
                region.y1 <= caption_box.y0 + 5 for region in regions
            ):
                continue
            above = [
                box
                for box in page.cluster_drawings()
                if box.y1 <= caption_box.y0 + 5 and min(box.width, box.height) > 40
            ]
            if above:
                regions.append(max(above, key=lambda box: box.y1))

        regions.sort(key=lambda box: (box.y0, box.x0))
        region_captions = [_nearest_caption(region, captions, "fig") for region in regions]
        for index, (region, caption) in enumerate(zip(regions, region_captions), 1):
            siblings = sorted(
                (box.x0, i)
                for i, (box, other) in enumerate(zip(regions, region_captions), 1)
                if other == caption
            )
            position = [i for _, i in siblings].index(index)
            path = image_dir / f"p{number}_{index}.png"
            page.get_pixmap(clip=region, dpi=200).save(path)
            documents.append(
                Document(
                    text="",
                    metadata={
                        "kind": "image",
                        "page": number,
                        "caption": _split_caption(caption, position, len(siblings)),
                        "image_path": str(path),
                    },
                )
            )
