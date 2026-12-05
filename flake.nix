{
  description = "Pinned Gufo source-extension package for GLM-5.3 Flash";
  inputs.gufo.url = "github:franzmoca/gufo/5e72071b486dfe18cf60d8f53c46fb52e70e79a5";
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
