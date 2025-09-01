#!/usr/bin/env python3
"""
Extract only transcript values from medical_final_transcripts.json
"""

import json

def extract_transcripts():
    """Extract only transcript values from the JSON file"""
    
    # Read the original JSON file
    with open('medical_final_transcripts.json', 'r') as f:
        data = json.load(f)
    
    # Extract only the transcript values from final_transcripts
    transcripts = []
    
    if 'final_transcripts' in data:
        for item in data['final_transcripts']:
            if 'transcript' in item:
                transcript = item['transcript'].strip()
                if transcript:  # Only add non-empty transcripts
                    transcripts.append(transcript)
    
    # Create new JSON with only transcripts
    result = {
        "transcripts": transcripts,
        "total_transcripts": len(transcripts)
    }
    
    # Save to new file
    with open('medical_transcripts_only.json', 'w') as f:
        json.dump(result, f, indent=2)
    
    print(f"Extracted {len(transcripts)} transcripts")
    print("Saved to medical_transcripts_only.json")
    
    # Print first few transcripts as preview
    print("\nFirst 5 transcripts:")
    for i, transcript in enumerate(transcripts[:5]):
        print(f"{i+1}. {transcript[:100]}{'...' if len(transcript) > 100 else ''}")

if __name__ == "__main__":
    extract_transcripts()
