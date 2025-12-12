"""
Industrial Sensor Monitoring Project - Setup Script
Run this to create the project structure
"""

import os

def create_project_structure():
    """Create the complete project directory structure"""
    
    directories = [
        'data/raw',
        'data/processed',
        'notebooks',
        'src',
        'models',
        'tests',
        '.github/workflows'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✓ Created {directory}/")
    
    # Create __init__.py files
    init_files = ['src/__init__.py', 'tests/__init__.py']
    for init_file in init_files:
        with open(init_file, 'w') as f:
            f.write("")
        print(f"✓ Created {init_file}")
    
    print("\n✅ Project structure created successfully!")
    print("\nNext steps:")
    print("1. Download NASA dataset from: https://data.nasa.gov/Aerospace/CMAPSS-Jet-Engine-Simulated-Data/ff5v-kuh6")
    print("2. Place train_FD001.txt in data/raw/")
    print("3. Run the data preprocessing script")

if __name__ == "__main__":
    create_project_structure()