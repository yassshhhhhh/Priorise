import os
import fitz  # PyMuPDF
import json
from dotenv import load_dotenv

import openai
import base64
from PIL import Image
from io import BytesIO
import matplotlib.colors as mcolors
import chromadb
import tiktoken
import hashlib

# Keep only these lines after import
load_dotenv()

openai.api_key = os.getenv("OPENAI_API_KEY")

# Helper to convert RGB (float) to hex
def rgb_to_hex(color):
    if not color:
        return None
    r, g, b = color[:3]
    return mcolors.to_hex((r, g, b))

# Extract legend items and their colors near the chart
def extract_legend_entries(page, chart_bbox, padding=50):
    legend_metadata = []

    # Expand search area around the chart
    search_area = fitz.Rect(
        chart_bbox.x0 - padding,
        chart_bbox.y0 - padding,
        chart_bbox.x1 + padding,
        chart_bbox.y1 + padding
    )

    print(f"Search area: {search_area}")

    # Get all drawing objects
    drawings = page.get_drawings()
    print(f"Found {len(drawings)} drawing objects on page")

    # Accept additional types safely
    shapes = [d for d in drawings if d["type"] in {"rect", "line", "path", "s"}]
    print(f"Legend candidate shapes (rect/line/path/s): {len(shapes)}")

    if not shapes:
        print("No usable shapes found.")
        return legend_metadata

    # Iterate over shapes and extract color + text
    for idx, shape in enumerate(shapes):
        shape_rect = shape.get("rect")
        if not shape_rect:
            print(f"Skipping shape {idx + 1}: No rect info.")
            continue

        try:
            rect = fitz.Rect(shape_rect)
        except Exception as e:
            print(f"Skipping shape {idx + 1}: Invalid rect format ({e})")
            continue

        # Optional: skip degenerate shapes
        if rect.width == 0 and rect.height == 0:
            print(f"Skipping shape {idx + 1}: Zero-size shape.")
            continue

        if not rect.intersects(search_area):
            continue

        # Get color (fill preferred over stroke)
        color = shape.get("fill") or shape.get("color")
        hex_color = rgb_to_hex(color)

        if not hex_color:
            print(f"Shape {idx + 1} has no color.")
            continue

        print(f"Shape {idx + 1}: color={hex_color}, rect={rect}")

        # Find nearby text spans
        nearby_text = None
        min_dist = float("inf")

        for block in page.get_text("dict")["blocks"]:
            if block["type"] != 0:
                continue
            for line in block["lines"]:
                for span in line["spans"]:
                    try:
                        text_rect = fitz.Rect(span["bbox"])
                    except Exception:
                        continue

                    # Check if there is any intersection
                    intersection = rect.intersect(text_rect)
                    if intersection.is_empty:  # No intersection
                        # Calculate the minimum distance between the rectangles
                        horizontal_distance = max(0, max(rect.x0 - text_rect.x1, text_rect.x0 - rect.x1))
                        vertical_distance = max(0, max(rect.y0 - text_rect.y1, text_rect.y0 - rect.y1))
                        
                        # Calculate the Euclidean distance between the closest points
                        distance = (horizontal_distance ** 2 + vertical_distance ** 2) ** 0.5
                    else:
                        distance = 0  # If there's an intersection, distance is 0

                    # Check if the distance and vertical alignment are within tolerance
                    if distance < 50 and abs(text_rect.y0 - rect.y0) < 15:
                        if distance < min_dist:
                            nearby_text = span["text"].strip()
                            min_dist = distance



        if nearby_text:
            print(f"Matched text: '{nearby_text}' at distance {min_dist:.2f}")
            legend_metadata.append({
                "label": nearby_text,
                "color": hex_color
            })
        else:
            print(f"No nearby text found for shape {idx + 1}")

    if not legend_metadata:
        print("No legend items extracted.")

    return legend_metadata


def extract_charts_with_titles_from_pdf(pdf_path, output_dir="output/charts_with_titles", metadata_file="metadata.json"):
    os.makedirs(output_dir, exist_ok=True)

    doc = fitz.open(pdf_path)
    zoom = 2
    vertical_title_margin = 40

    extracted_charts = []
    page_metadata = {}

    for page_num, page in enumerate(doc):
        print(f"\nProcessing Page {page_num + 1}...")

        clusters = page.cluster_drawings(x_tolerance=10, y_tolerance=10)

        text_blocks = page.get_text("blocks")
        page_text = ""
        for block in text_blocks:
            page_text += block[4] + "\n"

        if not clusters:
            print("  ⚠ No drawing clusters found.")
            continue

        page_charts = []

        for cluster_index, chart_bbox in enumerate(clusters):
            title_text = None
            title_rect = None

            for block in text_blocks:
                block_rect = fitz.Rect(block[:4])
                if (block_rect.intersects(fitz.Rect(chart_bbox.x0, chart_bbox.y0 - vertical_title_margin,
                                                    chart_bbox.x1, chart_bbox.y0))):
                    if block_rect.height > 5 and block[4].strip():
                        title_rect = block_rect
                        title_text = block[4].strip()
                        break

            # Do NOT expand bbox
            extended_bbox = chart_bbox

            # Extract legend entries for this chart
            legend_entries = extract_legend_entries(page, chart_bbox)

            try:
                mat = fitz.Matrix(zoom, zoom)
                pix = page.get_pixmap(matrix=mat, clip=extended_bbox)
                img_path = os.path.join(
                    output_dir,
                    f"page_{page_num + 1}_chart_{cluster_index + 1}.png"
                )
                pix.save(img_path)

                chart_data = {
                    "image": img_path,
                    "title": title_text if title_text else "(no title)",
                    "legend": legend_entries 
                }

                page_charts.append(chart_data)
                print(f"Saved chart with title: {title_text or '(none)'}")
                if legend_entries:
                    print(f"  ↳ Extracted {len(legend_entries)} legend items")

            except Exception as e:
                print(f"Error rendering chart {cluster_index + 1}: {e}")

        if page_charts:
            page_metadata[page_num + 1] = {
                "text": page_text.strip(),
                "charts": page_charts
            }

    with open(metadata_file, "w", encoding="utf-8") as f:
        json.dump(page_metadata, f, ensure_ascii=False, indent=4)

    doc.close()
    return page_metadata

def find_relevant_metadata(question, page_metadata):
    # Preprocess the question and metadata (simple case-insensitive search)
    question_lower = question.lower()
    
    # Store matches and their "relevance" scores
    page_scores = {}

    # Iterate over each page in the metadata
    for page_num, data in page_metadata.items():
        page_text = data["text"].lower()  # Lowercase for case-insensitive comparison
        # Also consider chart titles (lowercase for case-insensitive comparison)
        for chart in data["charts"]:
            chart_title = chart["title"].lower()  # Lowercase chart title

            # Combine the page text and the chart title into a single string
            combined_text = page_text + " " + chart_title

        # Simple keyword-based match: count the number of common words
        match_score = len([word for word in question_lower.split() if word in combined_text])

        if match_score > 0:
            page_scores[page_num] = match_score

    # Sort pages based on match score (higher is better)
    sorted_pages = sorted(page_scores.items(), key=lambda x: x[1], reverse=True)

    # Get the most relevant page (highest match score)
    if sorted_pages:
        best_page_num = sorted_pages[0][0]
        return page_metadata[best_page_num]
    else:
        return None  # No match found

# ---------------------
# Encode image to base64
# ---------------------
def encode_image_to_base64(image_path):
    with open(image_path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode("utf-8")

# ---------------------
# Send prompt to GPT-4o
# ---------------------
def ask_gpt4o(question, page_text, image_paths, chart_titles=None):
    chart_titles_text = "\n".join(f"- {title}" for title in chart_titles or [])

    prompt_text = f"""
You are a data analyst reviewing a page from a business report. This page contains:

- **Textual content** explaining data and insights
- One or more **charts or graphs**, which may be of any type (e.g., bar chart, line chart, pie chart, area chart, stacked column, etc.)

Your task is to:
1. Carefully **read the text content** to understand the context.
2. Carefully **analyze the charts**. Each chart may contain:
   - Multiple categories or variables
   - Legends with color codes
   - Titles, axis labels, percentages, etc.
3. Identify the **chart(s) most relevant** to the user's question.
4. From those charts, extract the correct information using:
   - Axis titles and scales
   - Legends and colors
   - Data labels (if present)

Avoid guessing. Your answer must be backed by visual evidence from the chart and/or page text.

---

**User Question**:
{question}

---

**Text Content from Page**:
\"\"\"
{page_text}
\"\"\"

---

**Chart Titles on the Page**:
{chart_titles_text or '(No titles found)'}

---

**Instructions**:
- Determine which chart best answers the question.
- Use all visual cues (titles, axes, legends, labels) to interpret the correct data.
- If the chart is ambiguous or unclear, say so.
- Respond with a clear, concise summary based on the most relevant chart and the text.
"""
    print ("PROMPT TEXT")
    print (prompt_text)
    # return prompt_text
    messages = [
        {
            "role": "user",
            "content": [{"type": "text", "text": prompt_text}] + [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{encode_image_to_base64(path)}"
                    }
                } for path in image_paths
            ]
        }
    ]

    response = openai.chat.completions.create(
        model="gpt-4o",
        messages=messages,
        max_tokens=1000,
        temperature=0.3
    )
    print(response.usage)
    return response.choices[0].message.content, response.usage.total_tokens

# Vector Embedding and file hashing. - 9/26/25

def get_file_hash(filepath):
    with open(filepath, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()

# Till here


if __name__ == "__main__":
    PDF_PATH = r"C:\Users\Yashraj\Downloads\Kantar_FMCG_Pulse__Q2__2024.pdf"
    # metadata = extract_charts_with_titles_from_pdf(PDF_PATH)
    # print(metadata)
    # print("\nMetadata for pages:")
    # for page, data in metadata.items():
    #     print(f"Page {page}:")
    #     print(f"  Text: {data['text'][:200]}...")  # Show first 200 chars of page text
    #     for chart in data["charts"]:
    #         print(f"    - Chart Title: {chart['title']} → {chart['image']}")

    # Vector Embedding. - 9/26/25

    # For hashing file content.
    file_hash = get_file_hash(PDF_PATH)
    print(file_hash)

    # Persistent, saved locally
    client = chromadb.PersistentClient(path="./my-chromadb")

    # IMPORTANT: Creating collection if it doesn't exists
    # collection = client.create_collection('metadata')

    # for deleting the collection
      # client.delete_collection('metadata')

    embedding_model = "text-embedding-ada-002"
    # For Token count
    encoding = tiktoken.encoding_for_model(embedding_model)
    total_tokens_usage = 0

    # # Example: storing page-level chunks with embeddings
    # for page_num, data in metadata.items():
    #     text = data['text']
    #     charts = data['charts']
    #     chart_titles = [chart["title"] for chart in charts if chart["title"]]
    #     chart_titles_str = "-*&*-".join(chart_titles) if chart_titles else "(no titles)"
    #     print(chart_titles_str, "ch")

    #     image_paths_list = [chart["image"] for chart in charts if chart["image"]]
    #     image_paths_str = "-*&*-".join(image_paths_list) if image_paths_list else ""
    #     print(image_paths_str, "ip")

    #     # Combine text and chart titles for richer context
    #     # full_context = text + " " + " ".join(chart_titles) + " ".join(image_paths_list)
    #     full_context = text

    #     # Calculate tokens for embedding
    #     num_tokens = len(encoding.encode(full_context))
    #     print(f"Page {page_num} tokens: {num_tokens}", "Tokens for Page Embedding.")
    #     total_tokens_usage += num_tokens

    #     # Get embedding
    #     embedding_response = openai.embeddings.create(input=full_context, model=embedding_model)
    #     embedding = embedding_response.data[0].embedding
    #     print(embedding_response.usage)
    #     # Store in chromaDB
    #     collection.add(
    #         ids=[f"{file_hash}_page_{page_num}"],
    #         documents=[full_context],
    #         embeddings=[embedding],
    #         metadatas=[{"page": page_num, "chart_titles": chart_titles_str, "image_paths": image_paths_str, "file_hash": file_hash}]
    #     )

    # IMPORTANT: Getting collection it it exists.
    collection = client.get_collection('metadata')
    # print(collection.get())

    # To query:
    user_query = "What is the FMCG quarterly growth in urban India?"

    # query_tokens = len(encoding.encode(user_query))
    # print(query_tokens, "Tokens for Query Embedding.")
    # total_tokens_usage += query_tokens
    # print(total_tokens_usage)

    query_emb = openai.embeddings.create(input=user_query, model=embedding_model)
    query_embedding = query_emb.data[0].embedding
    print(query_emb.usage)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=2,
        # where={"page": 3},
        # metric="cosine"
    )
    print("Semantic Search Results")
    print(results)

    documents_list = results["documents"][0]   # List of matched doc texts
    metadata_list = results["metadatas"][0]   # Corresponding metadata dicts


    page_texts = []
    chart_titles = []
    image_paths = []

    for doc_text, metadata in zip(documents_list, metadata_list):
        # Append document text
        page_texts.append(doc_text)

        # Extract chart titles, split by comma if present, else just one title
        titles_str = metadata.get("chart_titles", "")
        titles_list = titles_str.split("-*&*-")
        chart_titles.extend(titles_list)

        image_str = metadata.get("image_paths", "")
        image_paths_list = image_str.split("-*&*-")
        image_paths.extend(image_paths_list)

        # if "," in titles_str:
        #     titles = [t.strip() for t in titles_str.split(",") if t.strip()]
        # else:
        #     titles = [titles_str.strip()] if titles_str.strip() else []
        # chart_titles.extend(titles)


        # Extract image paths from doc_text by regex or fixed pattern, e.g., looking for "output/charts_with_titles\..."
        # import re
        # found_paths = re.findall(r'output/charts_with_titles\\page_\d+_chart_\d+\.png', doc_text)
        # image_paths.extend(found_paths)

    # Combine all page texts into one string
    combined_page_text = "\n\n".join(page_texts)

    print(combined_page_text)
    print(chart_titles)
    print(image_paths)

    answer = ask_gpt4o(
        question=user_query,
        page_text=combined_page_text,
        image_paths=image_paths,
        chart_titles=chart_titles,
    )

    print (f"QUESTION: {user_query}")
    print ("-------------------------------------")
    print (f"ANSWER: {answer}")

    # Till here

    # Example of how to use find_relevant_metadata to get content and image for a given question
    # question = "What is the FMCG quarterly growth in urban India?"
    # relevant_metadata = find_relevant_metadata(question, metadata)

    # if relevant_metadata:
    #     print("\nRelevant metadata for the question:")
    #     # print(f"Text: {relevant_metadata['text'][:200]}...")  # Show first 200 chars of text
    #     for chart in relevant_metadata["charts"]:
    #         print(f"  Chart Title: {chart['title']} → {chart['image']}")
    # else:
    #     print("\nNo relevant metadata found for the question.")

    # page_text = relevant_metadata["text"]
    # image_paths = [chart["image"] for chart in relevant_metadata["charts"]]
    # chart_titles = [chart["title"] for chart in relevant_metadata["charts"] if chart["title"]]

    # answer = ask_gpt4o(question, page_text, image_paths, chart_titles)
    # print (f"QUESTION: {question}")
    # print ("-------------------------------------")
    # print (f"ANSWER: {answer}")
