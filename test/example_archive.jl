# Exercise download, decompression, extraction and descriptor generation with
# synthetic structures. Set BPNET_TEST_LIVE_DATA=true to use the upstream data.
function prepare_test_dataset()
    if get(ENV, "BPNET_TEST_LIVE_DATA", "false") == "true"
        BPNetTrainer.download_dataset()
        return 5000
    end

    BPNetTrainer.switchdatasetdir!(mktempdir())
    n = 32
    mktempdir() do dir
        root = joinpath(dir, "archive")
        xsf = joinpath(root, "aenet-example-02-TiO2-Chebyshev", "TiO2-xsf")
        mkpath(xsf)
        for i in 1:n
            # Vary the energy and bond distances to exercise normalization.
            write(joinpath(xsf, "sample-$i.xsf"), """
                # total energy = $(-15.0 + 0.01i) eV

                ATOMS
                Ti 0.0 0.0 0.0 0.0 0.0 0.0
                O $(1.8 + 0.005i) 0.0 0.0 0.0 0.0 0.0
                O 0.0 $(2.0 - 0.004i) 0.0 0.0 0.0 0.0
                """)
        end
        tar = BPNetTrainer.Tar.create(root, joinpath(dir, "example.tar"))
        archive = tar * ".bz2"
        write(archive, transcode(BPNetTrainer.CodecBzip2.Bzip2Compressor, read(tar)))
        url = "file://" * (Sys.iswindows() ? "/" : "") * replace(archive, '\\' => '/', " " => "%20")
        BPNetTrainer.download_dataset(; url)
    end
    return n
end
