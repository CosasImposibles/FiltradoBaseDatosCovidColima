from analysis.views import train_dashboard_artifacts


def main():
    paths = train_dashboard_artifacts()
    print('Artefactos generados correctamente:')
    print(f"- Mortalidad: {paths['mortality_artifact']}")
    print(f"- Caso de estudio: {paths['case_study_artifact']}")


if __name__ == '__main__':
    main()
