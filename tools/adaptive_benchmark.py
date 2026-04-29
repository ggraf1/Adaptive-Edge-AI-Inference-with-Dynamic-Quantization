from quantize import VisionModel, DynamicQuantizer, AdaptiveInferenceEngine

def run_benchmark():
    # Initialize the base model (FP32)
    base_model = VisionModel("Legacy_Vision_Model_v1", precision="FP32")
    quantizer = DynamicQuantizer(base_model)

    # We want to measure the trade-offs between model accuracy, inference latency, and memory footprint
    # for different quantization levels.

    precisions = ["FP32", "INT8", "INT4"]
    results = []

    for precision in precisions:
        model = quantizer.quantize(precision)
        results.append({
            "Quantization Level": precision,
            "Accuracy (%)": model.accuracy,
            "Latency (ms)": model.latency_ms,
            "Memory Footprint (MB)": model.memory_mb
        })

    return results

def print_markdown_table(results):
    print("## Performance Characterization")
    print("")
    print("| Quantization Level | Accuracy (%) | Latency (ms) | Memory Footprint (MB) |")
    print("|---|---|---|---|")
    for res in results:
        print(f"| {res['Quantization Level']} | {res['Accuracy (%)']:.1f} | {res['Latency (ms)']:.1f} | {res['Memory Footprint (MB)']:.1f} |")
    print("")

if __name__ == "__main__":
    results = run_benchmark()
    print_markdown_table(results)

    # Simple demonstration of the Adaptive Inference Engine
    print("## Adaptive Inference Engine Demonstration")
    print("")
    engine = AdaptiveInferenceEngine(DynamicQuantizer(VisionModel("TestModel")))

    scenarios = [
        {"load": 0.2, "power": "HIGH"},
        {"load": 0.6, "power": "MEDIUM"},
        {"load": 0.9, "power": "LOW"},
    ]

    for s in scenarios:
        res = engine.run_inference("dummy_data", device_load=s["load"], power_constraint=s["power"])
        print(f"- **Scenario:** Load={s['load']}, Power={s['power']} => Selected Precision: {res['precision']}, Accuracy: {res['accuracy']}%, Latency: {res['latency_ms']}ms")
