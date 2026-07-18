import tkinter as tk
from tkinter import messagebox
import joblib
import os

class ParkinsonSeverityGUI:
    def __init__(self, root, model, scaler, label_encoder):
        self.root = root
        self.root.title("Parkinson's Disease Severity Predictor")
        self.root.geometry("900x700")
        
        # Set loaded model components
        self.model = model
        self.scaler = scaler
        self.label_encoder = label_encoder
        
        # Set thresholds
        self.mild_threshold = 16.78
        self.moderate_threshold = 25.70
        
        # Feature definitions with descriptions
        self.features = [
            ('age', 'Age (years)'),
            ('sex', 'Sex (0=Male, 1=Female)'),
            ('test_time', 'Test Time (days since recruitment)'),
            ('Jitter(%)', 'Jitter Percentage'),
            ('Jitter(Abs)', 'Jitter Absolute'),
            ('Jitter:RAP', 'Jitter RAP'),
            ('Jitter:PPQ5', 'Jitter PPQ5'),
            ('Jitter:DDP', 'Jitter DDP'),
            ('Shimmer', 'Shimmer'),
            ('Shimmer(dB)', 'Shimmer dB'),
            ('Shimmer:APQ3', 'Shimmer APQ3'),
            ('Shimmer:APQ5', 'Shimmer APQ5'),
            ('Shimmer:APQ11', 'Shimmer APQ11'),
            ('Shimmer:DDA', 'Shimmer DDA'),
            ('NHR', 'NHR'),
            ('HNR', 'HNR'),
            ('RPDE', 'RPDE'),
            ('DFA', 'DFA'),
            ('PPE', 'PPE')
        ]
        
        self.entries = {}
        self.create_gui()
    
    def create_gui(self):
        # Main frame
        main_frame = tk.Frame(self.root, padx=20, pady=20)
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Title
        title_label = tk.Label(main_frame, text="Parkinson's Disease Severity Predictor", 
                               font=('Helvetica', 16, 'bold'))
        title_label.grid(row=0, column=0, columnspan=2, pady=(0, 20))
        
        # Instructions
        instructions = tk.Label(main_frame, 
                               text="Enter the voice measurement values below to predict disease severity",
                               font=('Helvetica', 10))
        instructions.grid(row=1, column=0, columnspan=2, pady=(0, 15))
        
        # Feature input frame
        feature_frame = tk.LabelFrame(main_frame, text="Voice Measurements", padx=15, pady=15)
        feature_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 15))
        
        # Create input fields for each feature
        for i, (feature, description) in enumerate(self.features):
            row = i // 2
            col = (i % 2) * 2
            
            # Label
            label = tk.Label(feature_frame, text=f"{description}:")
            label.grid(row=row, column=col, sticky=tk.W, padx=(0, 5), pady=5)
            
            # Entry
            entry = tk.Entry(feature_frame, width=15)
            entry.grid(row=row, column=col+1, sticky=tk.W, padx=(0, 20), pady=5)
            self.entries[feature] = entry
        
        # Buttons frame
        button_frame = tk.Frame(main_frame)
        button_frame.grid(row=3, column=0, columnspan=2, pady=15)
        
        # Predict button
        predict_button = tk.Button(button_frame, text="Predict Severity", 
                                   command=self.predict_severity, bg='lightblue')
        predict_button.grid(row=0, column=0, padx=10)
        
        # Clear button
        clear_button = tk.Button(button_frame, text="Clear All", 
                                  command=self.clear_entries)
        clear_button.grid(row=0, column=1, padx=10)
        
        # Load sample button
        sample_button = tk.Button(button_frame, text="Load Sample Data", 
                                   command=self.load_sample_data)
        sample_button.grid(row=0, column=2, padx=10)
        
        # Results frame
        results_frame = tk.LabelFrame(main_frame, text="Prediction Results", padx=15, pady=15)
        results_frame.grid(row=4, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 15))
        
        # Result label
        self.result_label = tk.Label(results_frame, 
                                      text="Enter values and click 'Predict Severity'", 
                                      font=('Helvetica', 12))
        self.result_label.grid(row=0, column=0, pady=10)
        
        # Confidence label
        self.confidence_label = tk.Label(results_frame, text="", font=('Helvetica', 10))
        self.confidence_label.grid(row=1, column=0, pady=5)
        
        # Severity thresholds info
        info_frame = tk.LabelFrame(main_frame, text="Severity Classification Thresholds", padx=10, pady=10)
        info_frame.grid(row=5, column=0, columnspan=2, sticky=(tk.W, tk.E))
        
        info_text = f"Mild:     motor_UPDRS < {self.mild_threshold:.2f}\n"
        info_text += f"Moderate: {self.mild_threshold:.2f} <= motor_UPDRS < {self.moderate_threshold:.2f}\n"
        info_text += f"Severe:   motor_UPDRS >= {self.moderate_threshold:.2f}"
        
        info_label = tk.Label(info_frame, 
                              text=info_text, 
                              font=('Helvetica', 9))
        info_label.grid(row=0, column=0)
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
    
    def predict_severity(self):
        try:
            import pandas as pd
            import numpy as np
            
            # Get values from entries
            values = []
            for feature, _ in self.features:
                value = self.entries[feature].get()
                if value.strip() == '':
                    messagebox.showwarning("Missing Value", f"Please enter a value for {feature}")
                    return
                try:
                    values.append(float(value))
                except ValueError:
                    messagebox.showerror("Invalid Input", f"Invalid value for {feature}. Please enter a number.")
                    return
            
            # Create DataFrame
            feature_names = [f[0] for f in self.features]
            input_data = pd.DataFrame([values], columns=feature_names)
            
            # Scale the input
            input_scaled = self.scaler.transform(input_data)
            
            # Predict
            prediction_encoded = self.model.predict(input_scaled)[0]
            prediction = self.label_encoder.inverse_transform([prediction_encoded])[0]
            
            # Get probability if available
            if hasattr(self.model, 'predict_proba'):
                probabilities = self.model.predict_proba(input_scaled)[0]
                confidence = probabilities[prediction_encoded] * 100
                self.confidence_label.config(text=f"Confidence: {confidence:.1f}%")
            else:
                self.confidence_label.config(text="")
            
            # Display result with color coding
            result_text = f"Predicted Severity: {prediction}"
            self.result_label.config(text=result_text)
            
            # Color coding
            if prediction == 'Mild':
                self.result_label.config(fg='green')
            elif prediction == 'Moderate':
                self.result_label.config(fg='orange')
            else:  # Severe
                self.result_label.config(fg='red')
            
        except Exception as e:
            messagebox.showerror("Prediction Error", f"Error during prediction: {str(e)}")
    
    def clear_entries(self):
        for entry in self.entries.values():
            entry.delete(0, tk.END)
        self.result_label.config(text="Enter values and click 'Predict Severity'", fg='black')
        self.confidence_label.config(text="")
    
    def load_sample_data(self):
        # Load sample data from the dataset
        try:
            import pandas as pd
            script_dir = os.path.dirname(os.path.abspath(__file__))
            parent_dir = os.path.dirname(script_dir)
            data_path = os.path.join(parent_dir, "parkinsons_updrs.data")
            df = pd.read_csv(data_path)
            
            # Get a random sample
            sample = df.iloc[0]
            
            # Fill entries with sample values
            for feature, _ in self.features:
                if feature in sample:
                    self.entries[feature].delete(0, tk.END)
                    self.entries[feature].insert(0, str(sample[feature]))
            
            messagebox.showinfo("Sample Data", "Sample data loaded from the dataset")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load sample data: {e}")

def main():
    try:
        root = tk.Tk()
        root.withdraw()  # Hide window initially
        
        # Load model before showing window
        script_dir = os.path.dirname(os.path.abspath(__file__))
        try:
            model = joblib.load(os.path.join(script_dir, 'severity_model.pkl'))
            scaler = joblib.load(os.path.join(script_dir, 'scaler.pkl'))
            label_encoder = joblib.load(os.path.join(script_dir, 'label_encoder.pkl'))
        except Exception as e:
            root.destroy()
            print(f"Error loading model files: {e}")
            print("Please run parkinson_classification.py first to generate the required files.")
            return
        
        root.deiconify()  # Show window
        
        app = ParkinsonSeverityGUI(root, model, scaler, label_encoder)
        root.mainloop()
        
    except Exception as e:
        print(f"Error initializing GUI: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
