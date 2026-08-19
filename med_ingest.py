# med_ingest.py
# System Framework: PyTorch-compatible recursive text chunking architecture for medical text data

import os
from langchain_text_splitters import RecursiveCharacterTextSplitter

class MedicalDataIngestor:
    def __init__(self, chunk_size: int = 400, chunk_overlap: int = 40):
        """
        Initializes the text chunking mechanism for medical guidelines and clinical text.
        Prioritizes paragraph breaks (\n\n) and sentence boundaries to keep medical terms together.
        """
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

    def process_medical_file(self, file_path: str) -> list:
        """
        Loads a clinical document asset and splits it structurally into optimized chunks 
        ready to transform into PyTorch dense vector embeddings.
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Target clinical document path missing: {file_path}")
            
        with open(file_path, 'r', encoding='utf-8') as f:
            raw_content = f.read()
            
        print(f"[INGEST] Parsing medical text asset... Raw data load: {len(raw_content)} characters.")
        
        # Segmenting medical text while preserving strict clinical semantic boundaries
        segmented_chunks = self.text_splitter.create_documents([raw_content])
        print(f"[SUCCESS] Structuring complete. Generated {len(segmented_chunks)} medical vector chunks.")
        
        return segmented_chunks

if __name__ == "__main__":
    # Generate a mock clinical text file to validate our text splitting logic
    mock_clinical_guideline = "mock_clinical_guideline.txt"
    with open(mock_clinical_guideline, 'w', encoding='utf-8') as f:
        f.write("Clinical Protocol 1.0: Diabetes Mellitus Treatment Framework. All clinical units "
                "must cross-reference baseline HbA1c metrics quarterly. Patients presenting with metrics "
                "above 7.0% must clear mandatory diagnostic screening workflows.\n\n"
                "Clinical Protocol 2.0: Patient Safety and Electronic Health Records. Patient files "
                "must preserve data locally without unvetted cloud transfer workflows to maintain strict HIPAA compliance.")

    # Execute the text validation loop
    pipeline = MedicalDataIngestor(chunk_size=150, chunk_overlap=20)
    data_fragments = pipeline.process_medical_file(mock_clinical_guideline)
    
    # Render outputs to screen to verify the data splits perfectly
    for i, fragment in enumerate(data_fragments[:3]):
        print(f"\n--- Structured Medical Vector Chunk {i+1} ---")
        print(fragment.page_content)
