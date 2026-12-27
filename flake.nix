{
  description = "Pinned Gufo source-extension package for GLM-5.3 Flash";
  inputs.gufo.url = "github:gufo-org/gufo/80fa31892f3cb0e94a93af9e29291b6935376ff7";
  outputs = { self, gufo }: {
    packages.x86_64-linux.default = gufo.packages.x86_64-linux.default.override {
      extensions = [ self.outPath ];
    };
    lib.x86_64-linux.mkServe = args: gufo.lib.mkGufoServe (args // {
      system = "x86_64-linux";
      gufo = self.packages.x86_64-linux.default;
    });
  };
}
