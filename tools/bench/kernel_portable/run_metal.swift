// Lance le MSL émis par compile_slang.sh sur un Mac Apple Silicon.
// swiftc -O run_metal.swift -o run_metal -framework Metal
import Foundation
import Metal

struct Failure: Error, CustomStringConvertible {
    let description: String
    init(_ message: String) { description = message }
}

func file(_ path: String, bytes: Int) throws -> Data {
    let data = try Data(contentsOf: URL(fileURLWithPath: path), options: .mappedIfSafe)
    guard data.count == bytes else { throw Failure("Taille inattendue pour \(path)") }
    return data
}

func buffer(_ data: Data, on device: MTLDevice) throws -> MTLBuffer {
    let result = data.withUnsafeBytes { bytes in
        device.makeBuffer(bytes: bytes.baseAddress!, length: bytes.count, options: .storageModeShared)
    }
    guard let result else { throw Failure("Allocation Metal impossible") }
    return result
}

func crop(_ image: Data, width: Int, height: Int) -> Data {
    if width == 960 && height == 540 { return image }
    var cropped = Data(capacity: width * height * 128)
    for row in 0..<height {
        let start = row * 960 * 128
        cropped.append(image[start..<(start + width * 128)])
    }
    return cropped
}

struct Bench {
    let device: MTLDevice
    let queue: MTLCommandQueue
    let pipeline: MTLComputePipelineState
    let weights: MTLBuffer
    let bias: MTLBuffer

    func dispatch(input: MTLBuffer, output: MTLBuffer, width: Int, height: Int, count: Int) throws -> Double {
        guard let command = queue.makeCommandBuffer(), let encoder = command.makeComputeCommandEncoder()
        else { throw Failure("File de calcul Metal indisponible") }
        var shape = SIMD2<UInt32>(UInt32(width), UInt32(height))
        encoder.setComputePipelineState(pipeline)
        for (i, item) in [input, weights, bias, output].enumerated() {
            encoder.setBuffer(item, offset: 0, index: i)
        }
        encoder.setBytes(&shape, length: MemoryLayout.size(ofValue: shape), index: 4)
        let groups = MTLSize(width: (width + 15) / 16, height: (height + 3) / 4, depth: 1)
        let threads = MTLSize(width: 128, height: 1, depth: 1)
        for _ in 0..<count { encoder.dispatchThreadgroups(groups, threadsPerThreadgroup: threads) }
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else { throw command.error ?? Failure("Commande Metal inachevée") }
        return (command.gpuEndTime - command.gpuStartTime) * 1_000_000 / Double(count)
    }

    func run(image: Data, oracleDirectory: String, width: Int, height: Int) throws -> [String: Any] {
        let pixels = crop(image, width: width, height: height)
        let expected = try file("\(oracleDirectory)/cuda-direct-\(width)x\(height).f16", bytes: pixels.count)
        let input = try buffer(pixels, on: device)
        guard let output = device.makeBuffer(length: pixels.count, options: .storageModeShared)
        else { throw Failure("Allocation de sortie impossible") }
        memset(output.contents(), 0xff, pixels.count)
        _ = try dispatch(input: input, output: output, width: width, height: height, count: 1)
        let got = output.contents().bindMemory(to: UInt16.self, capacity: pixels.count / 2)
        var different = 0, differentBorder = 0, maxAbs = 0.0, sumSquared = 0.0
        try expected.withUnsafeBytes { raw in
            let reference = raw.bindMemory(to: UInt16.self)
            for i in reference.indices {
                let actual = Double(Float16(bitPattern: got[i]))
                let baseline = Double(Float16(bitPattern: reference[i]))
                guard actual.isFinite && baseline.isFinite else { throw Failure("Sortie non finie à \(i)") }
                if got[i] != reference[i] {
                    different += 1
                    let x = (i / 64) % width, y = (i / 64) / width
                    if x == 0 || y == 0 || x + 1 == width || y + 1 == height { differentBorder += 1 }
                }
                let delta = actual - baseline
                sumSquared += delta * delta
                maxAbs = max(maxAbs, abs(delta))
            }
        }
        var batches: [Double] = []
        if width == 960 {
            _ = try dispatch(input: input, output: output, width: width, height: height, count: 12)
            for _ in 0..<8 {
                batches.append(try dispatch(input: input, output: output, width: width, height: height, count: 24))
            }
        }
        return ["width": width, "height": height, "codes": pixels.count / 2, "codes_different": different,
                "border_codes_different": differentBorder, "max_abs": maxAbs,
                "rmse": sqrt(sumSquared / Double(pixels.count / 2)), "gpu_us_per_dispatch": batches]
    }
}

func run() throws {
    let args = CommandLine.arguments
    guard args.count == 5 else { throw Failure("Usage: run_metal apple.metal activations.f16 poids.bin dossier-oracles") }
    guard let gpu = MTLCreateSystemDefaultDevice(), let queue = gpu.makeCommandQueue() else { throw Failure("Metal indisponible") }
    let source = try String(contentsOfFile: args[1], encoding: .utf8)
    let options = MTLCompileOptions()
    options.fastMathEnabled = false
    let library = try gpu.makeLibrary(source: source, options: options)
    guard let function = library.makeFunction(name: "main_0") else { throw Failure("Point d’entrée main_0 absent") }
    let pipeline = try gpu.makeComputePipelineState(function: function)
    guard pipeline.threadExecutionWidth == 32 && pipeline.maxTotalThreadsPerThreadgroup >= 128 else {
        throw Failure("Cette variante demande quatre groupes SIMD de 32 fils")
    }
    let weightsSize = 64 * 3 * 3 * 64 * 2
    let filter = try file(args[3], bytes: weightsSize + 64 * 4)
    let activation = try file(args[2], bytes: 960 * 540 * 64 * 2)
    let bench = try Bench(device: gpu, queue: queue, pipeline: pipeline,
                          weights: buffer(filter.prefix(weightsSize), on: gpu), bias: buffer(filter.suffix(64 * 4), on: gpu))
    let reports = try [(31, 17), (960, 540)].map { size in
        try bench.run(image: activation, oracleDirectory: args[4], width: size.0, height: size.1)
    }
    let json = try JSONSerialization.data(withJSONObject: ["device": gpu.name, "results": reports],
                                          options: [.prettyPrinted, .sortedKeys])
    FileHandle.standardOutput.write(json)
    print()
}

do { try run() } catch { fputs("\(error)\n", stderr); exit(1) }
