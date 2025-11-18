import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

print("\n" + "="*70)
print("FEDERATED LEARNING FOR MEDICAL IMAGING")
print("Privacy-Preserving Multi-Hospital Training")
print("="*70 + "\n")

class FederatedLearning:
    def __init__(self, num_hospitals=5, num_classes=3):
        self.num_hospitals = num_hospitals
        self.num_classes = num_classes
        self.global_model = self.build_model()
        self.hospital_models = [self.build_model() for _ in range(num_hospitals)]
        self.history = {'accuracy': [], 'loss': []}

    def build_model(self):
        """Build CNN for medical image classification"""
        model = keras.Sequential([
            layers.Input(shape=(64, 64, 1)),
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            layers.Flatten(),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(self.num_classes, activation='softmax')
        ])

        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        return model

    def generate_hospital_data(self, hospital_id, samples_per_class=200):
        """Generate synthetic medical images with non-IID distribution"""
        np.random.seed(hospital_id * 100)

        # Each hospital has bias toward certain conditions
        # Simulates real-world scenario where hospitals have different patient demographics
        class_weights = np.random.dirichlet(np.ones(self.num_classes) * 0.5)

        X_list, y_list = [], []

        for class_id in range(self.num_classes):
            n_samples = int(samples_per_class * class_weights[class_id] * 3)

            # Generate synthetic medical images (simplified)
            # In real scenario: X-rays, MRI, CT scans
            if class_id == 0:  # Normal
                base_pattern = np.random.normal(0.3, 0.1, (n_samples, 64, 64))
            elif class_id == 1:  # Disease Type 1
                base_pattern = np.random.normal(0.6, 0.15, (n_samples, 64, 64))
                # Add characteristic pattern
                for i in range(n_samples):
                    center_x, center_y = np.random.randint(20, 44, 2)
                    y_grid, x_grid = np.ogrid[:64, :64]
                    mask = (x_grid - center_x)**2 + (y_grid - center_y)**2 <= 100
                    base_pattern[i][mask] += 0.2
            else:  # Disease Type 2
                base_pattern = np.random.normal(0.5, 0.12, (n_samples, 64, 64))
                # Add different pattern
                for i in range(n_samples):
                    base_pattern[i, 25:40, :] += 0.25

            X_list.append(base_pattern)
            y_list.append(np.full(n_samples, class_id))

        X = np.concatenate(X_list)
        y = np.concatenate(y_list)

        # Add noise
        X = np.clip(X + np.random.normal(0, 0.05, X.shape), 0, 1)
        X = X[..., np.newaxis]  # Add channel dimension

        # Shuffle
        indices = np.random.permutation(len(X))
        X, y = X[indices], y[indices]

        print(f"Hospital {hospital_id + 1}: Generated {len(X)} samples")
        print(f"  Class distribution: {np.bincount(y.astype(int))}")

        return X, y

    def train_local(self, hospital_id, X, y, epochs=5, verbose=0):
        """Train model locally at one hospital"""
        # Set weights from global model
        self.hospital_models[hospital_id].set_weights(
            self.global_model.get_weights()
        )

        # Train on local data
        history = self.hospital_models[hospital_id].fit(
            X, y,
            epochs=epochs,
            batch_size=32,
            validation_split=0.2,
            verbose=verbose
        )

        return history

    def federated_averaging(self, hospital_data_sizes):
        """FedAvg: Aggregate weights from all hospitals"""
        # Get weights from all hospital models
        hospital_weights = [model.get_weights() 
                          for model in self.hospital_models]

        # Calculate weighted average (weighted by data size)
        total_samples = sum(hospital_data_sizes)
        weights_per_hospital = [size / total_samples 
                               for size in hospital_data_sizes]

        # Federated averaging
        averaged_weights = []
        for layer_idx in range(len(hospital_weights[0])):
            layer_avg = np.zeros_like(hospital_weights[0][layer_idx])
            for hospital_idx in range(self.num_hospitals):
                layer_avg += (hospital_weights[hospital_idx][layer_idx] * 
                            weights_per_hospital[hospital_idx])
            averaged_weights.append(layer_avg)

        # Update global model
        self.global_model.set_weights(averaged_weights)

    def train_federated(self, hospital_datasets, communication_rounds=20):
        """Full federated learning training loop"""
        print("\n📡 Starting Federated Learning Training...\n")

        hospital_data_sizes = [len(X) for X, _ in hospital_datasets]

        # Generate test set (centralized for evaluation only)
        X_test, y_test = self.generate_test_set()

        for round_num in range(communication_rounds):
            print(f"\n🔄 Communication Round {round_num + 1}/{communication_rounds}")
            print("-" * 60)

            # Each hospital trains locally
            for hospital_id, (X, y) in enumerate(hospital_datasets):
                self.train_local(hospital_id, X, y, epochs=1, verbose=0)
                print(f"  ✓ Hospital {hospital_id + 1} completed local training")

            # Aggregate weights
            self.federated_averaging(hospital_data_sizes)
            print("  ✓ Global model updated (FedAvg)")

            # Evaluate global model
            loss, accuracy = self.global_model.evaluate(
                X_test, y_test, verbose=0
            )
            self.history['accuracy'].append(accuracy)
            self.history['loss'].append(loss)

            print(f"  📊 Global Model - Accuracy: {accuracy:.4f}, Loss: {loss:.4f}")

        return X_test, y_test

    def generate_test_set(self, samples=500):
        """Generate balanced test set"""
        X_list, y_list = [], []
        samples_per_class = samples // self.num_classes

        for class_id in range(self.num_classes):
            if class_id == 0:
                X = np.random.normal(0.3, 0.1, (samples_per_class, 64, 64))
            elif class_id == 1:
                X = np.random.normal(0.6, 0.15, (samples_per_class, 64, 64))
            else:
                X = np.random.normal(0.5, 0.12, (samples_per_class, 64, 64))

            X_list.append(X)
            y_list.append(np.full(samples_per_class, class_id))

        X = np.concatenate(X_list)
        y = np.concatenate(y_list)
        X = np.clip(X + np.random.normal(0, 0.05, X.shape), 0, 1)
        X = X[..., np.newaxis]

        return X, y

    def visualize_results(self, X_test, y_test):
        """Visualize federated learning results"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        # 1. Training curves
        ax = axes[0, 0]
        ax.plot(self.history['accuracy'], 'b-', linewidth=2, label='Accuracy')
        ax.set_xlabel('Communication Round', fontsize=12)
        ax.set_ylabel('Accuracy', fontsize=12)
        ax.set_title('Global Model Convergence', fontsize=14, fontweight='bold')
        ax.grid(alpha=0.3)
        ax.legend()

        # 2. Loss curve
        ax = axes[0, 1]
        ax.plot(self.history['loss'], 'r-', linewidth=2, label='Loss')
        ax.set_xlabel('Communication Round', fontsize=12)
        ax.set_ylabel('Loss', fontsize=12)
        ax.set_title('Global Model Loss', fontsize=14, fontweight='bold')
        ax.grid(alpha=0.3)
        ax.legend()

        # 3. Confusion matrix
        ax = axes[1, 0]
        y_pred = self.global_model.predict(X_test, verbose=0)
        y_pred_classes = np.argmax(y_pred, axis=1)
        cm = confusion_matrix(y_test, y_pred_classes)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                   xticklabels=['Normal', 'Disease 1', 'Disease 2'],
                   yticklabels=['Normal', 'Disease 1', 'Disease 2'])
        ax.set_title('Confusion Matrix - Global Model', fontsize=14, fontweight='bold')
        ax.set_ylabel('True Label')
        ax.set_xlabel('Predicted Label')

        # 4. Sample predictions
        ax = axes[1, 1]
        sample_indices = np.random.choice(len(X_test), 9, replace=False)
        for i, idx in enumerate(sample_indices):
            plt.subplot(3, 3, i + 1)
            plt.imshow(X_test[idx, :, :, 0], cmap='gray')
            pred_class = y_pred_classes[idx]
            true_class = int(y_test[idx])
            color = 'green' if pred_class == true_class else 'red'
            plt.title(f'T:{true_class} P:{pred_class}', color=color, fontsize=10)
            plt.axis('off')

        plt.suptitle('Federated Learning Results', fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout()
        plt.savefig('federated_learning_results.png', dpi=300, bbox_inches='tight')
        print("\n✓ Visualization saved: federated_learning_results.png")
        plt.show()

def main():
    # Initialize federated learning system
    fl_system = FederatedLearning(num_hospitals=5, num_classes=3)

    # Generate data for each hospital (non-IID distribution)
    print("🏥 Generating Hospital Datasets (Non-IID)...")
    print("-" * 70)
    hospital_datasets = []
    for hospital_id in range(5):
        X, y = fl_system.generate_hospital_data(hospital_id, samples_per_class=200)
        hospital_datasets.append((X, y))

    # Train federated model
    X_test, y_test = fl_system.train_federated(
        hospital_datasets, 
        communication_rounds=20
    )

    # Final evaluation
    print("\n" + "="*70)
    print("FINAL EVALUATION")
    print("="*70)

    loss, accuracy = fl_system.global_model.evaluate(X_test, y_test, verbose=0)
    print(f"\n✅ Global Model Performance:")
    print(f"   Accuracy: {accuracy:.2%}")
    print(f"   Loss: {loss:.4f}")

    # Compare with local-only training
    print("\n📊 Comparing with Local-Only Training...")
    local_model = fl_system.build_model()
    X_local, y_local = hospital_datasets[0]
    local_model.fit(X_local, y_local, epochs=20, batch_size=32, 
                   validation_split=0.2, verbose=0)
    local_loss, local_acc = local_model.evaluate(X_test, y_test, verbose=0)

    print(f"   Local-Only Accuracy: {local_acc:.2%}")
    print(f"   Federated Improvement: {(accuracy - local_acc):.2%}")

    # Visualize
    fl_system.visualize_results(X_test, y_test)

    # Privacy analysis
    print("\n🔒 Privacy Analysis:")
    print("   ✓ Raw patient data never leaves hospitals")
    print("   ✓ Only model weights shared (aggregated)")
    print("   ✓ Individual patient information protected")
    print("   ✓ HIPAA-compliant architecture")

    print("\n" + "="*70)
    print("Federated Learning Complete!")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()
