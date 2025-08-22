#!/usr/bin/env node

const KeywordSpotter = require('./keyword-spotter');

function parseArgs() {
  const yargs = require('yargs/yargs');
  const { hideBin } = require('yargs/helpers');
  return yargs(hideBin(process.argv))
    .usage('Usage: $0 <model.onnx> [options]')
    .option('standardize', {
      describe: 'Enable standardization of MFCC features',
      type: 'boolean',
      default: false
    })
    .option('threshold', {
      describe: 'Detection threshold (default: 0.5)',
      type: 'number',
      default: 0.5
    })
    .option('hop', {
      alias: 'h',
      describe: 'Hop duration in seconds (default: 0.10)',
      type: 'number',
      default: 0.2
    })
    .option('device', {
      alias: 'd',
      describe: 'Audio input device (see `arecord -l`)',
      type: 'string',
      default: undefined
    })
    .option('cooldown', {
      describe: 'Detection cooldown in milliseconds (default: 500)',
      type: 'number',
      default: 1000
    })
    .demandCommand(1, 'You must specify the model.onnx path!')
    .help()
    .argv;
}

(async function main() {
  const argv = parseArgs();
  const spotter = new KeywordSpotter({
    modelPath: argv._[0],
    standardize: argv.standardize,
    threshold: argv.threshold,
    hopSeconds: argv.hop,
    device: argv.device,
    cooldown: argv.cooldown,
  });

  spotter.on('detection', ({ prob, timestamp }) => {
    console.log(`[${new Date(timestamp).toLocaleTimeString()}] DETECT prob=${prob.toFixed(3)}}`);
  });

  await spotter.start();
})();
