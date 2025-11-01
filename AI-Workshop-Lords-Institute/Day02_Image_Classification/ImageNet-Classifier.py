import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import torch
from torchvision.models import resnet18, ResNet18_Weights


# Load model and weights once
weights = ResNet18_Weights.DEFAULT
model = resnet18(weights=weights)
model.eval()
preprocess = weights.transforms()
labels = weights.meta.get("categories", [str(i) for i in range(1000)])


def predict(image_pil, top_k=5):
    """Run image classification and return top-k results."""
    if image_pil.mode != "RGB":
        image_pil = image_pil.convert("RGB")
    x = preprocess(image_pil).unsqueeze(0)
    with torch.inference_mode():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0]
        topk = torch.topk(probs, k=top_k)
    return [(labels[idx], float(probs[idx])) for idx in topk.indices]


class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Image Classifier (ResNet-18)")
        self.root.geometry("800x600")

        # Scrollable canvas for showing full image
        self.canvas_frame = tk.Frame(root)
        self.canvas_frame.pack(fill="both", expand=True, padx=8, pady=8)

        self.vbar = tk.Scrollbar(self.canvas_frame, orient="vertical")
        self.hbar = tk.Scrollbar(self.canvas_frame, orient="horizontal")
        self.canvas = tk.Canvas(
            self.canvas_frame,
            xscrollcommand=self.hbar.set,
            yscrollcommand=self.vbar.set,
            bg="#f0f0f0"
        )
        self.vbar.config(command=self.canvas.yview)
        self.hbar.config(command=self.canvas.xview)

        self.vbar.pack(side="right", fill="y")
        self.hbar.pack(side="bottom", fill="x")
        self.canvas.pack(side="left", fill="both", expand=True)

        # Keep references
        self.current_image = None     # PIL.Image
        self.tk_image_full = None     # ImageTk.PhotoImage

        # Buttons
        btn_frame = tk.Frame(root)
        btn_frame.pack(pady=5)
        tk.Button(btn_frame, text="Open Image", command=self.open_image).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="Classify", command=self.classify).pack(side=tk.LEFT, padx=5)

        # Results box
        self.result_text = tk.Text(root, height=10, width=80)
        self.result_text.pack(pady=10)

    def open_image(self):
        try:
            path = filedialog.askopenfilename(
                title="Select image",
                filetypes=[
                    ("Image files", ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.gif", "*.tif", "*.tiff")),
                    ("All files", "*")
                ]
            )
            if not path:
                self.result_text.delete(1.0, tk.END)
                self.result_text.insert(tk.END, "No file selected. Click 'Open Image' again.\n")
                return

            img = Image.open(path)
            self.current_image = img  # store PIL image for classification

            # Show full image on canvas (scrollable if too large)
            self.tk_image_full = ImageTk.PhotoImage(img)
            self.canvas.delete("all")
            self.canvas.create_image(0, 0, anchor="nw", image=self.tk_image_full)
            self.canvas.config(scrollregion=self.canvas.bbox("all"))

            # Clear old results
            self.result_text.delete(1.0, tk.END)

        except Exception as e:
            messagebox.showerror("Error", f"Failed to open image:\n{e}")

    def classify(self):
        if self.current_image is None:
            messagebox.showinfo("Info", "Please open an image first.")
            return
        try:
            results = predict(self.current_image, top_k=5)
            self.result_text.delete(1.0, tk.END)
            self.result_text.insert(tk.END, "Top-5 Predictions:\n\n")
            for i, (label, prob) in enumerate(results, 1):
                self.result_text.insert(tk.END, f"{i}. {label}: {prob*100:.2f}%\n")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to classify image:\n{e}")


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
