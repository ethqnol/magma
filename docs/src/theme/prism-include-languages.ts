import siteConfig from '@generated/docusaurus.config';
import type * as PrismNamespace from 'prismjs';
import type {Optional} from 'utility-types';

export default function prismIncludeLanguages(
  PrismObject: typeof PrismNamespace,
): void {
  const {
    themeConfig: {prism},
  } = siteConfig;
  const {additionalLanguages} = prism as {additionalLanguages: string[]};

  const PrismBefore = globalThis.Prism;
  globalThis.Prism = PrismObject;

  additionalLanguages.forEach((lang) => {
    if (lang === 'php') {
      require('prismjs/components/prism-markup-templating.js');
    }
    require(`prismjs/components/prism-${lang}`);
  });

  // Register Mojo 1.x grammar extending Prism's Python grammar.
  if (PrismObject.languages.python) {
    PrismObject.languages.mojo = PrismObject.languages.extend('python', {
      keyword:
        /\b(?:and|as|assert|async|await|break|captured|case|class|comptime|continue|def|deinit|del|elif|else|except|finally|fn|for|from|global|if|imm|import|in|is|lambda|match|mut|nonlocal|not|or|out|owned|pass|raise|raises|read|ref|return|struct|trait|try|var|where|while|with|yield)\b/,
      builtin:
        /\b(?:Bool|BFloat16|DType|Float16|Float32|Float64|Int|Int32|Int64|IndexList|List|Optional|SIMD|Scalar|Self|String|UInt8|UInt32|UInt64|abs|chr|len|materialize|max|min|print|range|repr|sqrt)\b/,
    });
  }

  delete (globalThis as Optional<typeof globalThis, 'Prism'>).Prism;
  if (typeof PrismBefore !== 'undefined') {
    globalThis.Prism = PrismObject;
  }
}
