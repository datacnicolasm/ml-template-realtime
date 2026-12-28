// Pipeline declarativo de la plantilla ML Real-Time.
// Estrategia de ramas: feature/* → dev → release → main
// Mapeo de entornos: dev → pt, release → qa, main → prod.

pipeline {
    agent any

    parameters {
        choice(
            name: 'TARGET_ENV',
            choices: ['auto', 'pt', 'qa', 'prod'],
            description: 'Entorno del bundle. auto lo infiere desde la rama.'
        )
        booleanParam(
            name: 'DEPLOY_BUNDLE',
            defaultValue: false,
            description: 'Si es true, intenta desplegar el bundle (requiere credenciales del workspace).'
        )
    }

    environment {
        PYTHONUNBUFFERED = '1'
    }

    stages {
        stage('Checkout') {
            steps {
                checkout scm
            }
        }

        stage('Resolve environment') {
            steps {
                script {
                    def branch = env.BRANCH_NAME ?: env.GIT_BRANCH ?: ''
                    branch = branch.replaceFirst('^origin/', '')

                    if (params.TARGET_ENV && params.TARGET_ENV != 'auto') {
                        env.BUNDLE_TARGET = params.TARGET_ENV
                    } else if (branch == 'main') {
                        env.BUNDLE_TARGET = 'prod'
                    } else if (branch == 'release' || branch.startsWith('release/')) {
                        env.BUNDLE_TARGET = 'qa'
                    } else if (branch == 'dev' || branch.startsWith('dev/')) {
                        env.BUNDLE_TARGET = 'pt'
                    } else {
                        // feature/* y otras ramas: solo calidad, sin deploy.
                        env.BUNDLE_TARGET = 'pt'
                    }

                    env.IS_FEATURE_BRANCH = (branch.startsWith('feature/') || branch.startsWith('feature')) ? 'true' : 'false'
                    echo "Rama=${branch} | target=${env.BUNDLE_TARGET} | feature=${env.IS_FEATURE_BRANCH}"
                }
            }
        }

        stage('Test & Lint') {
            steps {
                sh '''
                    python3 -m venv .venv
                    . .venv/bin/activate
                    pip install --upgrade pip
                    pip install -r requirements.txt
                    pip install -e ".[dev]"
                    pytest -q
                '''
            }
        }

        stage('Build Package') {
            steps {
                sh '''
                    . .venv/bin/activate
                    python -m build
                '''
            }
        }

        stage('Validate Bundle') {
            when {
                expression { return env.IS_FEATURE_BRANCH != 'true' }
            }
            steps {
                // Requiere Databricks CLI y autenticación del workspace correspondiente.
                sh """
                    databricks bundle validate -t ${env.BUNDLE_TARGET}
                """
            }
        }

        stage('Deploy') {
            when {
                allOf {
                    expression { return params.DEPLOY_BUNDLE == true }
                    expression { return env.IS_FEATURE_BRANCH != 'true' }
                }
            }
            steps {
                // Descomentar y completar cuando existan las credenciales de cada entorno.
                // Antes del deploy, resolver model_version desde el alias del entorno.
                // pt:   perfil/token del workspace de pruebas
                // qa:   credenciales del workspace QA
                // prod: credenciales del workspace de producción
                //
                // withCredentials([string(credentialsId: "databricks-token-${env.BUNDLE_TARGET}", variable: 'DATABRICKS_TOKEN')]) {
                //     sh "databricks bundle deploy -t ${env.BUNDLE_TARGET} --var model_version=${MODEL_VERSION}"
                // }
                echo "Deploy parametrizado para target ${env.BUNDLE_TARGET}. Habilitar cuando las credenciales estén configuradas."
            }
        }
    }

    post {
        always {
            echo 'Pipeline ml-template-realtime finalizado.'
        }
        failure {
            echo 'El pipeline falló. Revisar pytest, build o validate del bundle.'
        }
    }
}
