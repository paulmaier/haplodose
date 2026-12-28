#!/usr/bin/env nextflow

// haplodose: from the public haplotype panel to the result tables and figures.
//
//   nextflow run . -resume                    the real data: reads one region of the public panel over the internet
//   nextflow run . -profile test              made-up data: no download, minutes on a laptop, what CI runs
//   nextflow run . -profile test,docker       the same inside the container
//
// Each process is one step. Nextflow works out the order from what flows where, runs steps that do not
// depend on each other at the same time (the four training runs), and with -resume reuses finished steps
// whose inputs have not changed. Sizes and addresses are in nextflow.config.

// 1. Read one region of the phased panel and the sample labels. Skipped with made-up data.
process FETCH_REGION {
    input:
    val region

    output:
    path 'hbb.*'

    script:
    """
    bcftools view -r ${region} -v snps -m2 -M2 -q 0.05:minor -Ob -o hbb.bcf ${params.panel_url}
    bcftools index hbb.bcf
    bcftools convert --haplegendsample hbb hbb.bcf
    curl -sSL -o hbb.meta.tsv.bgz ${params.meta_url}
    """
}

// 2. Split people into sets (whole families together) and choose the SNP panel.
process PREPARE {
    input:
    path files, stageAs: 'data/*'

    output:
    path 'data'

    script:
    """
    python -m haplodose.data --prefix data/hbb
    """
}

// 2, with made-up data: write input files in the same formats, then split and choose the panel.
process PREPARE_SYNTHETIC {
    output:
    path 'data'

    script:
    """
    mkdir data
    python -m haplodose.data --synthetic --people ${params.people} --prefix data/hbb
    """
}

// 3. Train one network. Four tasks: two designs, each on everyone and on European training people only.
process TRAIN {
    tag "${name}"
    publishDir params.outdir, mode: 'copy'

    input:
    tuple val(network), val(name), val(regions)
    path data

    output:
    tuple val(regions), path(name)

    script:
    def only = regions ? "--regions ${regions}" : ''
    """
    python -m haplodose.train --prefix data/hbb --network ${network} ${only} --out ${name} \\
        --epochs ${params.epochs} --cases ${params.train_cases} --val-cases ${params.val_cases} --device ${params.device}
    """
}

// 4. Score every model on test people: the mother's side, and two-copy fetuses found.
process EVALUATE {
    publishDir params.outdir, mode: 'copy'

    input:
    path data
    path networks

    output:
    path 'eval'

    script:
    """
    python -m haplodose.evaluate --prefix data/hbb --networks ${networks.sort { it.name }.join(' ')} --out eval \\
        --cases ${params.test_cases} --dz-cases ${params.dz_cases} --boot ${params.boot} --device ${params.device}
    """
}

// 5. Population shift: parents from each region, under both set-ups.
process SHIFT {
    publishDir params.outdir, mode: 'copy'

    input:
    path data
    path networks
    path networks_eur

    output:
    path 'shift'

    script:
    """
    python -m haplodose.shift --prefix data/hbb --networks ${networks.sort { it.name }.join(' ')} \\
        --networks-eur ${networks_eur.sort { it.name }.join(' ')} --out shift \\
        --cases ${params.shift_cases} --dz-cases ${params.shift_dz_cases} --boot ${params.shift_boot} --device ${params.device}
    """
}

// 6. One page with the main tables and figures. make_report.py is in bin/, which is on every task's PATH.
process REPORT {
    publishDir params.outdir, mode: 'copy'

    input:
    path eval
    path shift

    output:
    path 'report.md'

    script:
    def note = params.synthetic ? "--note 'Made-up data and tiny training runs: this page shows that the pipeline works. Its numbers mean nothing.'" : ''
    """
    make_report.py --eval ${eval} --shift ${shift} --out report.md ${note}
    """
}

workflow {
    data = params.synthetic ? PREPARE_SYNTHETIC() : PREPARE(FETCH_REGION(params.region))

    // every pairing of a design with a set of training people: [network, folder name, regions]
    runs = channel.of('cnn', 'gru')
        .combine(channel.of(['', ''], ['_eur', 'EUR']))
        .map { network, suffix, regions -> [network, network + suffix, regions] }
    trained = TRAIN(runs, data)

    everyone = trained.filter { regions, folder -> !regions }.map { regions, folder -> folder }.collect()
    eur_only = trained.filter { regions, folder -> regions }.map { regions, folder -> folder }.collect()

    REPORT(EVALUATE(data, everyone), SHIFT(data, everyone, eur_only))
}
