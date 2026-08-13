import os, sys

if __name__ == "__main__":
    root = os.path.dirname(os.path.abspath(__file__))
    if root not in sys.path:
        sys.path.insert(0, root)
    ui_path = os.path.join(root, "ui", "streamlit_app.py")
    os.system(f'streamlit run "{ui_path}"')