import UIKit
import PhotosUI
import CoreML

class ViewController: UIViewController {

    private let imageView = UIImageView()
    private let predictLabel = UILabel()
    private let pickButton = UIButton(type: .system)

    private var coremlModel: MobileNetV3SmallClassifier?

    override func viewDidLoad() {
        super.viewDidLoad()
        view.backgroundColor = .systemBackground

        setupUI()
        loadModel()
    }

    // MARK: - Load CoreML Model
    private func loadModel() {
        do {
            let config = MLModelConfiguration()
            let model = try MobileNetV3SmallClassifier(configuration: config)
            self.coremlModel = model
            print("✅ CoreML classifier model loaded")
        } catch {
            print("❌ Failed to load model: \(error)")
        }
    }

    // MARK: - UI Setup
    private func setupUI() {
        // Image preview
        imageView.translatesAutoresizingMaskIntoConstraints = false
        imageView.contentMode = .scaleAspectFit
        imageView.backgroundColor = UIColor.systemGray6
        imageView.layer.cornerRadius = 12
        imageView.clipsToBounds = true
        view.addSubview(imageView)

        // Label
        predictLabel.translatesAutoresizingMaskIntoConstraints = false
        predictLabel.font = UIFont.systemFont(ofSize: 20, weight: .semibold)
        predictLabel.textAlignment = .center
        predictLabel.numberOfLines = 0
        predictLabel.textColor = .label
        predictLabel.text = "Pick a photo to run the model."
        view.addSubview(predictLabel)

        // Button
        pickButton.translatesAutoresizingMaskIntoConstraints = false
        pickButton.setTitle("Pick Photo", for: .normal)
        pickButton.titleLabel?.font = UIFont.systemFont(ofSize: 18, weight: .medium)
        pickButton.backgroundColor = .systemBlue
        pickButton.setTitleColor(.white, for: .normal)
        pickButton.layer.cornerRadius = 10
        pickButton.addTarget(self, action: #selector(onPick), for: .touchUpInside)
        view.addSubview(pickButton)

        // Constraints
        NSLayoutConstraint.activate([
            imageView.topAnchor.constraint(equalTo: view.safeAreaLayoutGuide.topAnchor, constant: 40),
            imageView.leadingAnchor.constraint(equalTo: view.leadingAnchor, constant: 20),
            imageView.trailingAnchor.constraint(equalTo: view.trailingAnchor, constant: -20),
            imageView.heightAnchor.constraint(equalToConstant: 260),

            predictLabel.topAnchor.constraint(equalTo: imageView.bottomAnchor, constant: 20),
            predictLabel.leadingAnchor.constraint(equalTo: view.leadingAnchor, constant: 20),
            predictLabel.trailingAnchor.constraint(equalTo: view.trailingAnchor, constant: -20),

            pickButton.topAnchor.constraint(equalTo: predictLabel.bottomAnchor, constant: 30),
            pickButton.centerXAnchor.constraint(equalTo: view.centerXAnchor),
            pickButton.widthAnchor.constraint(equalToConstant: 160),
            pickButton.heightAnchor.constraint(equalToConstant: 50)
        ])
    }

    // MARK: - Pick Photo
    @objc private func onPick() {
        print("📸 Pick Photo tapped")

        var config = PHPickerConfiguration()
        config.filter = .images
        config.selectionLimit = 1

        let picker = PHPickerViewController(configuration: config)
        picker.delegate = self
        present(picker, animated: true)
    }

    // MARK: - Run Model
    private func runModel(on image: UIImage) {
        print("🧠 Running CoreML classifier on image")

        guard let model = coremlModel else {
            print("❌ coremlModel is nil")
            return
        }

        guard let buffer = image.pixelBuffer(width: 224, height: 224) else {
            print("❌ Failed to convert UIImage to pixelBuffer")
            return
        }

        do {
            let prediction = try model.prediction(input: buffer)
            let label = prediction.classLabel

            print("✅ Prediction:", label)

            DispatchQueue.main.async {
                self.predictLabel.text = label
            }
        } catch {
            print("❌ Prediction error:", error)
        }
    }
}

// MARK: - PHPicker Delegate
extension ViewController: PHPickerViewControllerDelegate {
    func picker(_ picker: PHPickerViewController, didFinishPicking results: [PHPickerResult]) {
        print("📸 Picker finished, results count = \(results.count)")
        picker.dismiss(animated: true)

        guard let provider = results.first?.itemProvider,
              provider.canLoadObject(ofClass: UIImage.self) else {
            print("⚠️ No image provider")
            return
        }

        provider.loadObject(ofClass: UIImage.self) { object, error in
            if let error = error {
                print("❌ loadObject error:", error)
                return
            }

            if let img = object as? UIImage {
                DispatchQueue.main.async {
                    self.imageView.image = img
                }
                self.runModel(on: img)
            } else {
                print("⚠️ Loaded object is not UIImage")
            }
        }
    }
}

// MARK: - UIImage → CVPixelBuffer
extension UIImage {
    func pixelBuffer(width: Int, height: Int) -> CVPixelBuffer? {
        let attrs = [
            kCVPixelBufferCGImageCompatibilityKey: kCFBooleanTrue!,
            kCVPixelBufferCGBitmapContextCompatibilityKey: kCFBooleanTrue!
        ] as CFDictionary

        var pixelBuffer: CVPixelBuffer?
        CVPixelBufferCreate(kCFAllocatorDefault,
                            width,
                            height,
                            kCVPixelFormatType_32ARGB,
                            attrs,
                            &pixelBuffer)

        guard let buffer = pixelBuffer else { return nil }

        CVPixelBufferLockBaseAddress(buffer, [])

        guard let context = CGContext(
            data: CVPixelBufferGetBaseAddress(buffer),
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: CVPixelBufferGetBytesPerRow(buffer),
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue
        ) else {
            CVPixelBufferUnlockBaseAddress(buffer, [])
            return nil
        }

        context.clear(CGRect(x: 0, y: 0, width: width, height: height))

        if let cgImage = self.cgImage {
            context.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))
        }

        CVPixelBufferUnlockBaseAddress(buffer, [])
        return buffer
    }
}
