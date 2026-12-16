import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import joblib
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression

# ನಿಖರವಾಗಿ dp.py ಇರುವ ಫೋಲ್ಡರ್ (/storage/emulated/0/upup)
folder = Path(__file__).resolve().parent

# ಡೇಟಾಸೆಟ್ ಲೋಡ್ ಮಾಡಿ
data = pd.read_csv(folder / "house1_data.csv")

# ಡೇಟಾ ಸ್ವಚ್ಛಗೊಳಿಸಿ (Clean dataset)
categorical_columns = ["state", "district", "area_type", "location_name"]
for col in categorical_columns:
    data[col] = data[col].fillna("Unknown").astype(str).str.strip()

model_path = folder / "house_price_model.pkl"

# ಒಂದು ವೇಳೆ .pkl ಫೈಲ್ ಇಲ್ಲದಿದ್ದರೆ, ತಾನಾಗಿಯೇ Train ಮಾಡಿ Save ಮಾಡುತ್ತದೆ
if not model_path.exists():
    features = ["state", "district", "area_type", "area_sqft", "bedrooms", "bathrooms", "parking"]
    X = data[features]
    y = data["final_price"]

    preprocessor = ColumnTransformer(
        transformers=[("cat", OneHotEncoder(handle_unknown="ignore"), ["state", "district", "area_type"])],
        remainder="passthrough"
    )
    model = Pipeline([("preprocessor", preprocessor), ("regressor", LinearRegression())])
    model.fit(X, y)
    joblib.dump(model, model_path)
else:
    model = joblib.load(model_path)

# Main window
root = tk.Tk()
root.title("House Price Prediction System")
root.configure(bg="#e8f0fe")

heading = tk.Label(
    root,
    text="HOUSE PRICE PREDICTION",
    font=("Arial", 16, "bold"),
    bg="#e8f0fe",
    fg="#1a237e"
)
heading.pack(pady=10)

frame = tk.Frame(root, bg="#e8f0fe")
frame.pack(pady=5, padx=10)


def create_combo(label, row, values):
    tk.Label(frame, text=label, font=("Arial", 11), bg="#e8f0fe").grid(
        row=row, column=0, padx=8, pady=6, sticky="w"
    )
    combo = ttk.Combobox(frame, font=("Arial", 11), width=20, values=values, state="readonly")
    combo.grid(row=row, column=1, padx=8, pady=6)
    return combo


def create_input(label, row):
    tk.Label(frame, text=label, font=("Arial", 11), bg="#e8f0fe").grid(
        row=row, column=0, padx=8, pady=6, sticky="w"
    )
    entry = tk.Entry(frame, font=("Arial", 11), width=22)
    entry.grid(row=row, column=1, padx=8, pady=6)
    return entry


states = sorted(data["state"].unique().tolist())

state_combo = create_combo("State:", 0, states)
district_combo = create_combo("District:", 1, [])
area_type_combo = create_combo("Area Type:", 2, [])
location_combo = create_combo("Location Name:", 3, [])

area_entry = create_input("Area (Sqft):", 4)
bedroom_combo = create_combo("Bedrooms:", 5, [1, 2, 3, 4, 5, 6, 7, 8])
bathroom_combo = create_combo("Bathrooms:", 6, [1, 2, 3, 4, 5, 6])
parking_combo = create_combo("Parking:", 7, [0, 1, 2, 3, 4])


def update_district(event=None):
    state = state_combo.get()
    filtered = data[data["state"] == state]
    district_combo["values"] = sorted(filtered["district"].unique().tolist())
    district_combo.set("")
    area_type_combo.set("")
    area_type_combo["values"] = []
    location_combo.set("")
    location_combo["values"] = []


def update_area_type(event=None):
    state = state_combo.get()
    district = district_combo.get()
    filtered = data[(data["state"] == state) & (data["district"] == district)]
    area_type_combo["values"] = sorted(filtered["area_type"].unique().tolist())
    area_type_combo.set("")
    location_combo.set("")
    location_combo["values"] = []


def update_location(event=None):
    state = state_combo.get()
    district = district_combo.get()
    area_type = area_type_combo.get()
    filtered = data[
        (data["state"] == state) &
        (data["district"] == district) &
        (data["area_type"] == area_type)
    ]
    location_combo["values"] = sorted(filtered["location_name"].unique().tolist())
    location_combo.set("")


state_combo.bind("<<ComboboxSelected>>", update_district)
district_combo.bind("<<ComboboxSelected>>", update_area_type)
area_type_combo.bind("<<ComboboxSelected>>", update_location)


def predict_price():
    try:
        state = state_combo.get()
        district = district_combo.get()
        area_type = area_type_combo.get()
        location_name = location_combo.get()

        if not all([state, district, area_type, location_name]):
            messagebox.showerror("Input Error", "Please select all location details.")
            return

        area = float(area_entry.get())
        bedrooms = int(bedroom_combo.get())
        bathrooms = int(bathroom_combo.get())
        parking = int(parking_combo.get())

        if area <= 0:
            messagebox.showerror("Input Error", "Area must be greater than zero.")
            return

        input_data = pd.DataFrame([{
            "state": state,
            "district": district,
            "area_type": area_type,
            "area_sqft": area,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "parking": parking
        }])

        prediction = model.predict(input_data)
        price = float(prediction[0])

        result_label.config(text=f"Predicted Price: ₹{price:,.2f}", fg="green")
        messagebox.showinfo("Prediction Successful", f"Predicted House Price: ₹{price:,.2f}")

    except ValueError:
        messagebox.showerror("Input Error", "Please enter valid numerical values.")
    except Exception as e:
        messagebox.showerror("Prediction Error", str(e))


predict_button = tk.Button(
    root,
    text="PREDICT HOUSE PRICE",
    font=("Arial", 12, "bold"),
    bg="green",
    fg="white",
    width=22,
    command=predict_price
)
predict_button.pack(pady=10)

result_label = tk.Label(
    root,
    text="Predicted House Price will appear here",
    font=("Arial", 12, "bold"),
    bg="#e8f0fe",
    fg="blue"
)
result_label.pack(pady=8)

root.mainloop()
