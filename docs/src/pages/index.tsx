import type {ReactNode} from 'react';
import Link from '@docusaurus/Link';
import Layout from '@theme/Layout';
import CodeBlock from '@theme/CodeBlock';
import styles from './index.module.css';

const EXAMPLE_CODE = `import magma.nn as nn
from magma import Graph, OP, Symbol
from magma.nn import Module

struct TransformerBlock(Copyable, Module, Movable):
    var norm1: nn.RMSNorm
    var attn: nn.MultiHeadAttention
    var norm2: nn.RMSNorm
    var ffn: nn.SwiGLU

    def __init__(
        out self, d_model: Int, n_heads: Int, n_kv_heads: Int
    ):
        self.norm1 = nn.RMSNorm(d_model)
        self.attn = nn.MultiHeadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            num_kv_heads=n_kv_heads,
            is_causal=True,
            use_rope=True,
        )
        self.norm2 = nn.RMSNorm(d_model)
        self.ffn = nn.SwiGLU(d_model, hidden_dim=d_model * 2)

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        var h = g.op(OP.ADD, x, self.attn(g, self.norm1(g, x)))
        return g.op(OP.ADD, h, self.ffn(g, self.norm2(g, h)))`;

type Feature = {
  title: string;
  body: string;
  link: string;
  linkLabel: string;
};

const FEATURES: Feature[] = [
  {
    title: 'Compile-Time Static Graphs',
    body: 'Trace models into a Graph at comptime and unroll forward and backward execution inside Model[graph] with pre-allocated 64-byte aligned buffers and O(1) symbol lookup.',
    link: '/docs/guides/architecture',
    linkLabel: 'Architecture guide',
  },
  {
    title: 'PyTorch-Style Module & F',
    body: 'Build composable struct MyModel(Module) hierarchies with cached parameter weight sharing, model.train() / model.eval() mode control, and stateless magma.nn.functional ops.',
    link: '/docs/guides/modules',
    linkLabel: 'Module guide',
  },
  {
    title: 'Multi-DType & Mixed Precision',
    body: 'Compute across float32, float64, bfloat16, and float16 with automatic accum_dtype stability, explicit g.cast() boundaries, and int32/int64 index tensors.',
    link: '/docs/guides/multi-dtype',
    linkLabel: 'Multi-DType guide',
  },
  {
    title: 'Transformer-Ready Building Blocks',
    body: 'Includes RMSNorm, LayerNorm, RoPE, causal GQA MultiHeadAttention, SwiGLU, GELU, SiLU, Dropout, 3D integer CrossEntropyLoss, AdamW, SGD, clip_grad_norm, and LR schedulers.',
    link: '/docs/guides/transformer',
    linkLabel: 'Transformer tutorial',
  },
];

export default function Home(): ReactNode {
  return (
    <Layout
      title="Magma — Pure Mojo Deep Learning"
      description="Standalone deep learning framework written in pure Mojo 1.x with compile-time computation graphs and PyTorch-style Modules.">
      <header className={styles.hero}>
        <div className={styles.heroInner}>
          <div className={styles.heroCopy}>
            <div className={styles.eyebrow}>PURE MOJO 1.x · ZERO PYTHON CORE</div>
            <h1 className={styles.title}>
              <span className={styles.brandAccent}>Magma</span>
            </h1>
            <p className={styles.subtitle}>
              A standalone deep learning framework built from scratch in Mojo.
              Compile-time static computation graphs, zero-allocation in-place
              autograd, and PyTorch-style <code>Module</code> ergonomics.
            </p>
            <div className={styles.actions}>
              <Link className={styles.primaryBtn} to="/docs/getting-started">
                Get Started
              </Link>
              <Link className={styles.secondaryBtn} to="/docs/api/magma">
                API Reference
              </Link>
              <Link
                className={styles.ghostBtn}
                href="https://github.com/ethqnol/magma">
                GitHub
              </Link>
            </div>
            <div className={styles.installStrip}>
              <code>
                pixi workspace channel add --prepend https://prefix.dev/modular-community &amp;&amp; pixi add magma-mojo
              </code>
            </div>
          </div>
          <div className={styles.heroCode}>
            <CodeBlock language="mojo" title="TransformerBlock.mojo">
              {EXAMPLE_CODE}
            </CodeBlock>
          </div>
        </div>
      </header>

      <main className={styles.main}>
        <section className={styles.featuresSection}>
          <div className={styles.featureGrid}>
            {FEATURES.map((feat) => (
              <div key={feat.title} className={styles.featureCard}>
                <h3 className={styles.featureTitle}>{feat.title}</h3>
                <p className={styles.featureBody}>{feat.body}</p>
                <Link className={styles.featureLink} to={feat.link}>
                  {feat.linkLabel} →
                </Link>
              </div>
            ))}
          </div>
        </section>
      </main>
    </Layout>
  );
}
