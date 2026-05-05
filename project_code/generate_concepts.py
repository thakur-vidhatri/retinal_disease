"""
Generate a list of medical concepts for retinal disease using Groq LLM (GPT-OSS-Safeguard-20B).
The output will be saved to concepts/concepts.txt.
"""
import sys
from groq import Groq

PROMPT = (
    "You are an expert ophthalmologist and AI assistant. "
    "Generate a comprehensive, diverse, and non-redundant list of at least 50 medical concepts, findings, and anatomical structures "
    "that are relevant for diagnosing the following 7 retinal disease classes from fundus and OCT images: "
    "1. Age-related macular degeneration (AMD)\n2. Central serous chorioretinopathy (CSC)\n3. Diabetic retinopathy (DR)\n4. Epiretinal membrane (ERM)\n5. Retinal vein occlusion (RVO)\n6. Normal retina\n7. Glaucoma (Ganglion cell layer)  "
    "Include both common and rare findings, and cover anatomical, pathological, and disease-specific terms for these 7 classes only. "
    "Output one concept per line, no numbering, no explanations."
)

API_KEY = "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"

def main():
    try:
        client = Groq(api_key=API_KEY)
        print("Connecting to Groq API...")

        completion = client.chat.completions.create(
            model="openai/gpt-oss-safeguard-20b",
            messages=[
                {"role": "user", "content": PROMPT}
            ],
            temperature=0.7,
            max_completion_tokens=2048,
            top_p=1,
            stream=False,
            stop=None
        )

        # Get the full response content
        print("Full response received:")
        content = completion.choices[0].message.content
        print(content)
        concepts_list = [line.strip() for line in content.split("\n") if line.strip()]

        # Save to file
        with open("concepts/concepts.txt", "w", encoding="utf-8") as f:
            for concept in concepts_list:
                f.write(concept + "\n")

        print(f"Saved {len(concepts_list)} concepts to concepts/concepts.txt")
    except Exception as e:
        print(f"Error during concept generation: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
