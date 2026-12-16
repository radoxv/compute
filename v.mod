Module {
	name: 'compute'
	description: 'Capability-based compute devices, explicit transfers, fences, Roofline cost model, and DAG execution planning for V'
	version: '0.2.0'
	license: 'MIT'
	author: 'Lukasz Radkiewicz'
	repo_url: 'https://github.com/radoxv/compute'
	repo_branch: 'main'
	dependencies: [
		'https://github.com/radoxv/base',
		'https://github.com/radoxv/memory',
		'https://github.com/radoxv/kernels',
		'https://github.com/radoxv/tensor',
	]
}
